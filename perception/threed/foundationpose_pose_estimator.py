"""FoundationPose-backed 6D object pose estimation and tracking.

Wraps NVIDIA FoundationPose (CVPR 2024, model-based render-and-compare) as an
``ObjectPoseInterface`` backend.  The repo is installed via a ``.pth`` file
pointing at ``/opt/FoundationPose`` (see Dockerfile.ontouch.gpu), so its flat
top-level modules (``estimater``, ``Utils``) import directly.  Network weights
resolve to ``<repo>/weights/`` — a symlink to the mounted weights directory.

Hybrid lifecycle: ``register()`` on the first frame with a valid mask, then
``track_one()`` per frame.  Every frame gets frame-local quality metrics
computed by rendering the mesh at the predicted pose (nvdiffrast):

- ``mask_iou``  — rendered silhouette vs. the observed segmentation mask
- ``fitness``   — fraction of observed masked depth pixels whose depth residual
                  vs. the render is within ``depth_inlier_thresh_m`` (same
                  semantics as ICP fitness: how much of the observation the
                  model explains)
- ``icp_rmse``  — RMSE of those inlier residuals in metres (kept under the
                  legacy key so downstream consumers are unchanged)

When a tracked frame fails the quality gate, the next frame re-registers from
its segmentation mask instead of tracking — no temporal-smoothness assumptions
(the robot may move abruptly).
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import trimesh

import torch
import nvdiffrast.torch as dr

# FoundationPose flat-layout modules (via foundationpose.pth in site-packages).
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
from Utils import make_mesh_tensors, nvdiffrast_render

from perception.base import ObjectPoseInterface, ObjectPoseResult


# Scorer / refiner / rasterizer context are object-independent — share them
# across estimator instances (e.g. one per camera) to load the networks once.
_SHARED: Dict[str, Any] = {}


def _shared_models() -> Tuple[ScorePredictor, PoseRefinePredictor, Any]:
    if not _SHARED:
        _SHARED["scorer"] = ScorePredictor()
        _SHARED["refiner"] = PoseRefinePredictor()
        _SHARED["glctx"] = dr.RasterizeCudaContext()
    return _SHARED["scorer"], _SHARED["refiner"], _SHARED["glctx"]


def _as_K(intrinsics) -> np.ndarray:
    """Accept a 3×3 K or a {fx, fy, cx, cy} dict; return 3×3 float64 K."""
    if isinstance(intrinsics, dict):
        K = np.eye(3)
        K[0, 0] = intrinsics["fx"]
        K[1, 1] = intrinsics["fy"]
        K[0, 2] = intrinsics["cx"]
        K[1, 2] = intrinsics["cy"]
        return K
    K = np.asarray(intrinsics, dtype=np.float64)
    assert K.shape == (3, 3), f"intrinsics must be 3×3 or fx/fy/cx/cy dict, got {K.shape}"
    return K


def _decimate_with_colors(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Quadric-decimate via Open3D, re-attaching vertex colors by nearest vertex.

    FoundationPose renders the mesh hundreds of times per registration; SAM3D
    meshes (~500k faces) are needlessly heavy for a few-cm object.  Vertex
    colors carry the pose-disambiguating texture, so they must survive.
    """
    if len(mesh.faces) <= max_faces:
        return mesh

    import open3d as o3d
    from scipy.spatial import cKDTree

    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
    )
    simplified = m.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    new_v = np.asarray(simplified.vertices)
    new_f = np.asarray(simplified.triangles)

    colors = None
    if mesh.visual is not None and hasattr(mesh.visual, "vertex_colors") \
            and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        _, nn = cKDTree(np.asarray(mesh.vertices)).query(new_v)
        colors = np.asarray(mesh.visual.vertex_colors)[nn]

    out = trimesh.Trimesh(vertices=new_v, faces=new_f, vertex_colors=colors, process=False)
    logging.info(f"Decimated mesh {len(mesh.faces)} → {len(out.faces)} faces "
                 f"(colors {'kept' if colors is not None else 'absent'})")
    return out


class FoundationPoseEstimator(ObjectPoseInterface):
    """6D pose of a known (metric, colored) mesh from RGBD via FoundationPose.

    Args:
        mesh: trimesh.Trimesh or path to a mesh file. Must be metric scale.
        intrinsics: 3×3 K or {fx, fy, cx, cy} dict.
        est_refine_iter: refiner iterations for full registration.
        track_refine_iter: refiner iterations per tracked frame.
        mode: "hybrid" (register once, track, re-register on gate failure)
              or "register_every_frame".
        min_fitness / min_mask_iou / max_rmse_m: frame-local quality gate.
        depth_inlier_thresh_m: residual threshold defining fitness inliers.
        min_mask_px: minimum mask pixels required to attempt registration.
        max_faces: decimate the mesh above this face count (0 disables).
        debug_dir: FoundationPose debug output dir (None → /tmp, debug level 0).
    """

    stateful = True

    def __init__(
        self,
        mesh,
        intrinsics,
        *,
        est_refine_iter: int = 5,
        track_refine_iter: int = 2,
        mode: str = "hybrid",
        min_fitness: float = 0.4,
        min_mask_iou: float = 0.4,
        max_rmse_m: float = 0.01,
        depth_inlier_thresh_m: float = 0.01,
        min_mask_px: int = 200,
        max_faces: int = 20000,
        debug_dir: Optional[str] = None,
    ):
        assert mode in ("hybrid", "register_every_frame"), f"unknown mode: {mode}"
        if isinstance(mesh, (str, os.PathLike)):
            mesh = trimesh.load(str(mesh), force="mesh")
        if max_faces and max_faces > 0:
            mesh = _decimate_with_colors(mesh, max_faces)
        self.mesh = mesh
        self.K = _as_K(intrinsics)
        self.est_refine_iter = est_refine_iter
        self.track_refine_iter = track_refine_iter
        self.mode = mode
        self.min_fitness = min_fitness
        self.min_mask_iou = min_mask_iou
        self.max_rmse_m = max_rmse_m
        self.depth_inlier_thresh_m = depth_inlier_thresh_m
        self.min_mask_px = min_mask_px

        scorer, refiner, self._glctx = _shared_models()
        self._est = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=self._glctx,
            debug=0,
            debug_dir=debug_dir or "/tmp/foundationpose_debug",
        )
        self._mesh_tensors = make_mesh_tensors(mesh)
        self._pose: Optional[np.ndarray] = None
        self._pending_reregister = False

    # ------------------------------------------------------------------ API

    def update(self, *, color: np.ndarray, mask: Optional[np.ndarray],
               depth: np.ndarray, **kwargs: Any) -> ObjectPoseResult:
        """Estimate the object pose for one frame.

        Args:
            color: RGB uint8 [H, W, 3] (RGB order, not BGR).
            mask: binary segmentation mask [H, W] (>0 = object) — required for
                  registration frames, optional while tracking.
            depth: float depth in metres [H, W] (0 = invalid).

        Returns:
            ObjectPoseResult with pose_matrix = T_camera_from_cad (mesh frame)
            and extras {fitness, icp_rmse, mask_iou, mode_used, gate_ok,
            pca_scale_matrix, mesh_scale_scalar}.
        """
        mask_bool = None if mask is None else (np.asarray(mask) > 0)
        if mask_bool is not None and mask_bool.ndim == 3:
            mask_bool = mask_bool[..., 0]

        want_register = (
            self._pose is None
            or self.mode == "register_every_frame"
            or self._pending_reregister
        )
        can_register = mask_bool is not None and mask_bool.sum() >= self.min_mask_px

        if want_register and can_register:
            pose = self._est.register(
                K=self.K, rgb=color, depth=depth, ob_mask=mask_bool,
                iteration=self.est_refine_iter,
            )
            mode_used = "register"
        elif self._pose is not None:
            # No usable mask this frame — keep tracking (re-registration stays
            # pending until a frame with a mask arrives).
            pose = self._est.track_one(
                rgb=color, depth=depth, K=self.K, iteration=self.track_refine_iter,
            )
            mode_used = "track"
        else:
            # Never registered and this frame has no usable mask.
            return self._failure_result("register_skipped")

        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        fitness, rmse, mask_iou = self._frame_quality(pose, depth, mask_bool)
        gate_ok = (
            fitness >= self.min_fitness
            and mask_iou >= self.min_mask_iou
            and rmse <= self.max_rmse_m
        )

        # A bad tracked frame → re-register next frame. A bad registered frame
        # keeps the pending flag so the next frame tries registration again.
        self._pending_reregister = not gate_ok
        self._pose = pose

        return ObjectPoseResult(
            pose_matrix=pose,
            mesh=None,
            extras={
                "fitness": float(fitness),
                "icp_rmse": float(rmse),
                "mask_iou": float(mask_iou),
                "mode_used": mode_used,
                "gate_ok": bool(gate_ok),
                "pca_scale_matrix": np.eye(3),
                "mesh_scale_scalar": 1.0,
            },
        )

    def reset(self) -> None:
        self._pose = None
        self._pending_reregister = False
        self._est.pose_last = None

    # ------------------------------------------------------------- internals

    def _failure_result(self, mode_used: str) -> ObjectPoseResult:
        return ObjectPoseResult(
            pose_matrix=np.full((4, 4), np.nan),
            mesh=None,
            extras={
                "fitness": 0.0,
                "icp_rmse": float("inf"),
                "mask_iou": 0.0,
                "mode_used": mode_used,
                "gate_ok": False,
                "pca_scale_matrix": np.eye(3),
                "mesh_scale_scalar": 1.0,
            },
        )

    def _frame_quality(self, pose: np.ndarray, depth: np.ndarray,
                       mask_bool: Optional[np.ndarray]) -> Tuple[float, float, float]:
        """Render the mesh at `pose` and score it against the observation.

        Returns (fitness, rmse_m, mask_iou). When no observed mask is
        available, mask_iou is computed as 1.0 if the render is non-empty
        (no observation to contradict it) and fitness falls back to the
        rendered-silhouette depth residuals.
        """
        H, W = depth.shape[:2]
        ob_in_cams = torch.from_numpy(pose[None].astype(np.float32)).cuda()
        with torch.no_grad():
            _, depth_r, _ = nvdiffrast_render(
                K=self.K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=self._glctx,
                mesh_tensors=self._mesh_tensors, output_size=(H, W),
            )
        depth_r = depth_r[0].cpu().numpy()
        rendered = depth_r > 0.001

        if mask_bool is not None:
            observed = mask_bool & (depth > 0.001)
            union = (rendered | mask_bool).sum()
            mask_iou = float((rendered & mask_bool).sum() / union) if union else 0.0
        else:
            observed = rendered & (depth > 0.001)
            mask_iou = 1.0 if rendered.any() else 0.0

        n_obs = int(observed.sum())
        if n_obs == 0:
            return 0.0, float("inf"), mask_iou

        both = observed & rendered
        resid = np.abs(depth[both] - depth_r[both])
        inlier = resid < self.depth_inlier_thresh_m
        n_in = int(inlier.sum())
        fitness = n_in / n_obs
        rmse = float(np.sqrt(np.mean(resid[inlier] ** 2))) if n_in else float("inf")
        return float(fitness), rmse, mask_iou
