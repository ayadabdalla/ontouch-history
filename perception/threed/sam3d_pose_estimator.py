from __future__ import annotations

import builtins
import os
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import open3d as o3d
import torch
from hydra.utils import get_method, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from scipy.spatial.transform import Rotation as R

from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap

from perception.base import ObjectPoseResult, ObjectPoseInterface


# ── Hydra safety filters (from Meta's original SAM3D inference code) ──────────

_WHITELIST: List[Callable[[str], bool]] = [
    lambda target: target.split(".", 1)[0] in {"sam3d_objects", "torch", "torchvision", "moge"},
]

_BLACKLIST: List[Callable[[str], bool]] = [
    lambda target: get_method(target) in {
        builtins.exec, builtins.eval, builtins.__import__,
        os.kill, os.system, os.putenv, os.remove, os.removedirs, os.rmdir,
        os.fchdir, os.setuid, os.fork, os.forkpty, os.killpg,
        os.rename, os.renames, os.truncate, os.replace, os.unlink,
        os.fchmod, os.fchown, os.chmod, os.chown, os.chroot,
        os.lchown, os.getcwd, os.chdir,
        shutil.rmtree, shutil.move, shutil.chown,
        subprocess.Popen, builtins.help,
    },
]


def _check_hydra_safety(config: DictConfig) -> None:
    to_check = [config]
    while to_check:
        node = to_check.pop()
        if isinstance(node, DictConfig):
            to_check.extend(list(node.values()))
            if "_target_" in node:
                target = node["_target_"]
                if not any(f(target) for f in _WHITELIST) or any(f(target) for f in _BLACKLIST):
                    raise RuntimeError(
                        f"'{target}' is not permitted for Hydra instantiation — "
                        "update _WHITELIST / _BLACKLIST if this is intentional."
                    )
        elif isinstance(node, ListConfig):
            to_check.extend(list(node))


# ── SAM3D model bridge ────────────────────────────────────────────────────────

class _SAM3DModel:
    """Thin bridge to Meta's SAM3D InferencePipelinePointMap."""

    def __init__(self, config_file: str, compile: bool = False) -> None:
        os.environ["CUDA_HOME"] = os.environ.get("CONDA_PREFIX") or os.environ.get("CUDA_HOME", "/usr/local/cuda")
        os.environ["LIDRA_SKIP_INIT"] = "true"
        config = OmegaConf.load(config_file)
        config.rendering_engine = "pytorch3d"
        config.compile_model = compile
        config.workspace_dir = os.path.dirname(config_file)
        _check_hydra_safety(config)
        self._pipeline: InferencePipelinePointMap = instantiate(config)

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        pointmap: torch.Tensor,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        rgba = np.concatenate(
            [image[..., :3], (mask.astype(np.uint8) * 255)[..., None]], axis=-1
        )
        return self._pipeline.run(
            rgba, None, seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=True,
            use_vertex_color=True,
            stage1_inference_steps=None,
            pointmap=pointmap,
        )


# ── Camera-frame conventions ──────────────────────────────────────────────────

# OpenCV camera frame (+x right, +y down, +z forward) ↔ PyTorch3D camera frame
# (+x left, +y up, +z forward). A 180° rotation about the optical axis, and its own
# inverse — so the same matrix converts in both directions.
#
# SAM3D applies this conversion internally only to pointmaps produced by its own depth
# model (InferencePipelinePointMap.compute_pointmap); a pointmap handed in from outside
# is assumed to already be in the PyTorch3D frame. Everything SAM3D returns — the pose
# quaternion and translation — is in that frame too.
_CV_P3D_FLIP = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)


# ── SAM3DPoseEstimator ────────────────────────────────────────────────────────

class SAM3DPoseEstimator(ObjectPoseInterface):
    """
    SAM3D-based RGBD object reconstructor.

    Stateless: each update() is an independent inference pass — frame order
    does not matter. Returns pose, reconstructed mesh, and full model output.
    """

    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        pipeline_cfg_path: str,
        camera_name: str,
        T_robot_camera: Optional[np.ndarray] = None,
        compile: bool = False,
    ) -> None:
        self._model = _SAM3DModel(pipeline_cfg_path, compile=compile)
        self.intr = intrinsics
        self.camera_name = camera_name
        self.T_robot_camera = T_robot_camera
        self.last_update_t: float = 0.0

    # ── ObjectPoseInterface ────────────────────────────────────────────────

    def update(
        self,
        *,
        color: np.ndarray,
        mask: np.ndarray,
        depth: np.ndarray,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        seed: int = 0,
        **kwargs: Any,
    ) -> ObjectPoseResult:
        """Run SAM3D on one RGBD frame."""
        if color.ndim != 3 or color.shape[2] != 3:
            raise ValueError("color must be HxWx3")
        if mask.ndim != 2 or mask.shape != color.shape[:2]:
            raise ValueError("mask must be HxW matching color resolution")

        mask_bin = mask if mask.dtype == np.bool_ else (mask > 0)
        fx, fy = self.intr.get_focal_length()
        cx, cy = self.intr.get_principal_point()
        H, W = depth.shape

        # check the depth scale whether it is greater or smaller than 1.0, and scale the depth accordingly
        if depth_scale > 1.0:
            depth = depth.astype(np.float32) / float(depth_scale)
        else:
            depth = depth.astype(np.float32) * float(depth_scale)
        z = depth.astype(np.float32)
        z[~np.isfinite(z) | (z <= 0)] = 0.0
        z[z > depth_trunc] = 0.0

        u, v = np.meshgrid(np.arange(W), np.arange(H))
        pointmap = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
        pointmap = pointmap @ _CV_P3D_FLIP.T   # OpenCV → PyTorch3D camera frame
        pointmap[~mask_bin] = np.nan
        pointmap[z == 0] = np.nan

        if not np.isfinite(pointmap[mask_bin]).any():
            print("[warn] SAM3DPoseEstimator.update: no valid depth within mask — skipping frame")
            return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), mesh=None, extras={})

        sam_out = self._model(
            image=color,
            mask=mask_bin,
            pointmap=torch.from_numpy(pointmap).float(),
            seed=seed,
        )
        self.last_update_t = time.time()

        pose_matrix = np.eye(4, dtype=np.float32)
        if "translation" in sam_out and "rotation" in sam_out:
            t = _to_numpy(sam_out["translation"]).reshape(-1)[:3]
            q = _to_numpy(sam_out["rotation"]).reshape(-1)[:4]
            # SAM3D quaternions are PyTorch3D's scalar-first (w, x, y, z) — every producer
            # of this field routes through pytorch3d.transforms.matrix_to_quaternion. scipy
            # reads scalar-last (x, y, z, w), hence the roll.
            rot = R.from_quat(np.roll(q, -1)).as_matrix()
            # The pose maps the canonical object frame into the PyTorch3D camera frame;
            # re-express it in the OpenCV camera frame the rest of the repo works in. The
            # object frame is untouched, so the flip left-multiplies only.
            pose_matrix[:3, :3] = _CV_P3D_FLIP @ rot
            pose_matrix[:3, 3] = _CV_P3D_FLIP @ t

        _promoted = {"translation", "rotation", "mesh"}
        extras = {
            k: _to_numpy(v)
            for k, v in sam_out.items()
            if k not in _promoted
        }

        return ObjectPoseResult(
            pose_matrix=pose_matrix,
            mesh=sam_out.get("mesh"),
            extras=extras,
        )

    def reset(self) -> None:
        self.last_update_t = 0.0


def _to_numpy(x: Any) -> Any:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else x
