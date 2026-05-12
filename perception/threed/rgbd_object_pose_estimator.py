from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import open3d as o3d

from core.pointcloud import depth_color_mask_to_rgbd, twodpixels_to_pcd_indices
from perception.base import ObjectPoseResult, ObjectPoseInterface
from perception.threed.icp_tracker import (
    STABLE_CONFIG,
    OnlinePoseTracker,
    SingleObjectPoseTracker,
)
from perception.threed.o3d_utils import ContinuousO3DViewer

logger = logging.getLogger(__name__)


class RGBDObjectPoseEstimator(ObjectPoseInterface):
    """
    ICP-based RGBD object pose estimator.

    Stateful: maintains a pose trajectory across frames. Frame order matters —
    each update refines from the previous ICP result. Call reset() to restart.
    Requires a reference geometry (CAD mesh or point cloud) at construction.
    """

    stateful: bool = True

    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        cam2robot: np.ndarray,
        gt_geom: o3d.geometry.Geometry,
        *,
        pose_tracker_kwargs: Optional[Dict[str, Any]] = None,
        viewer: Optional[ContinuousO3DViewer] = None,
        min_update_interval: float = 0.033,
    ) -> None:
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4×4")

        self.intr = intrinsics
        self.cam2robot = cam2robot
        self.viewer = viewer
        self.min_update_interval = float(min_update_interval)
        self.manual_ref_indices: Optional[np.ndarray] = None
        self._last_update_t: float = 0.0

        cfg = dict(STABLE_CONFIG)
        if pose_tracker_kwargs:
            cfg.update(pose_tracker_kwargs)
        self.tracker: OnlinePoseTracker = SingleObjectPoseTracker(gt_geom, **cfg)

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _valid_shapes(color: np.ndarray, depth: np.ndarray, mask: Optional[np.ndarray]) -> bool:
        if color.ndim != 3 or depth.ndim != 2:
            return False
        if color.shape[:2] != depth.shape:
            return False
        if mask is not None and mask.shape != depth.shape:
            return False
        return True

    def _rate_limited(self, force_update: bool) -> bool:
        if force_update or self._last_update_t == 0.0:
            return False
        return (time.time() - self._last_update_t) < self.min_update_interval

    def _pixel_correspondences(
        self,
        obs_pixels: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray],
        pcd_cam: o3d.geometry.PointCloud,
        depth_scale: float,
        depth_trunc: float,
    ) -> Optional[np.ndarray]:
        """Map 2D pixel keypoints to ICP correspondence pairs (src_idx, tgt_idx)."""
        if obs_pixels is None or len(obs_pixels) == 0:
            return None

        if not isinstance(obs_pixels, np.ndarray):
            obs_pixels = np.array(obs_pixels)

        if obs_pixels.dtype == object:
            keep = np.array([p is not None and p[0] is not None for p in obs_pixels], dtype=bool)
            if not keep.any():
                return None
            xy = np.array([obs_pixels[i] for i in np.where(keep)[0]], dtype=np.float32)
        else:
            keep = ~np.isnan(obs_pixels).any(axis=1)
            if not keep.any():
                return None
            xy = obs_pixels[keep].astype(np.float32)

        xy = np.rint(xy).astype(np.int32)
        in_bounds = (xy[:, 0] >= 0) & (xy[:, 0] < depth.shape[1]) & \
                    (xy[:, 1] >= 0) & (xy[:, 1] < depth.shape[0])
        if not in_bounds.any():
            return None
        pts2d = xy[in_bounds]

        indices, _, valid, _ = twodpixels_to_pcd_indices(
            pts2d,
            depth=depth, mask=mask, intr=self.intr, cam2robot=self.cam2robot,
            pcd_robot=pcd_cam, depth_scale=depth_scale, depth_trunc=depth_trunc,
            radius=0.01,
        )
        good = (indices >= 0) & valid
        if not good.any():
            return None

        src_idx = indices[good].astype(np.int32)

        final_keep = np.zeros(obs_pixels.shape[0], dtype=bool)
        final_keep[np.where(keep)[0][in_bounds]] = True

        if self.manual_ref_indices is not None and \
                self.manual_ref_indices.shape[0] == obs_pixels.shape[0]:
            ref_idx = self.manual_ref_indices[final_keep][good]
            if ref_idx.shape[0] == src_idx.shape[0]:
                logger.info("Using manually-picked reference indices (%d pairs).", src_idx.shape[0])
                return np.stack([src_idx, ref_idx], axis=1)

        logger.info("Using trivial correspondence fallback (%d pairs).", src_idx.shape[0])
        return np.stack([src_idx, np.arange(src_idx.size, dtype=np.int32)], axis=1)

    def _update_viewer(
        self,
        pose: np.ndarray,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud,
        fitness: float,
        rmse: float,
    ) -> None:
        if self.viewer is None:
            return
        quality_ok = (
            fitness > STABLE_CONFIG["min_fitness"]
            and rmse < STABLE_CONFIG["max_rmse_multiplier"] * STABLE_CONFIG["icp_threshold"]
        )
        if not quality_ok:
            return
        if not self.viewer._ref_initialized and target is not None:
            self.viewer.init_reference(target)
            self.viewer._ref_initialized = True
        if not self.viewer._obs_initialized and source is not None:
            self.viewer.init_observation(source)
            self.viewer._obs_initialized = True
        if self.viewer._ref_initialized:
            self.viewer.update_reference(pose)
        if self.viewer._obs_initialized and source is not None:
            self.viewer.update_observation(source)

    # ── getters / setters ─────────────────────────────────────────────────────

    def get_pose(self) -> np.ndarray:
        return self.tracker.current_pose.copy()

    def get_trajectory(self) -> np.ndarray:
        traj = self.tracker.trajectory
        if not traj:
            return np.expand_dims(np.eye(4, dtype=np.float32), axis=0)
        return np.stack(traj).astype(np.float32)

    def set_reference_indices(self, ref_idx: Optional[np.ndarray]) -> None:
        self.manual_ref_indices = (
            None if ref_idx is None else np.asarray(ref_idx, dtype=np.int32).reshape(-1)
        )

    # ── ObjectPoseInterface ────────────────────────────────────────────────

    def update(
        self,
        *,
        color: np.ndarray,
        mask: np.ndarray,
        depth: np.ndarray,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        force_update: bool = True,
        object_observation_keypoints: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> ObjectPoseResult:
        """Align live RGBD frame to reference geometry; return pose + ICP metrics."""
        t0 = time.time()
        metrics: Dict[str, Any] = {
            "success": False, "fitness": 0.0, "rmse": float("inf"),
            "processing_time": 0.0, "frame_rate": 0.0, "point_count": 0,
        }

        if self._rate_limited(force_update):
            dt = max(t0 - self._last_update_t, 1e-6)
            metrics["frame_rate"] = 1.0 / dt
            return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), extras=metrics)

        if not self._valid_shapes(color, depth, mask):
            logger.warning("Invalid input shapes.")
            return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), extras=metrics)

        if (depth > 0).sum() < 0.1 * depth.size:
            logger.warning("Too little valid depth.")
            return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), extras=metrics)

        try:
            rgbd = depth_color_mask_to_rgbd(
                color, depth, mask, depth_scale=depth_scale, depth_trunc=depth_trunc
            )
            if rgbd is None:
                logger.warning("Failed to build RGBD image.")
                return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), extras=metrics)

            pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
            if len(pcd_cam.points) == 0:
                logger.warning("Empty point cloud.")
                return ObjectPoseResult(pose_matrix=np.eye(4, dtype=np.float32), extras=metrics)

            metrics["point_count"] = len(pcd_cam.points)

            raw_corres = self._pixel_correspondences(
                object_observation_keypoints, depth, mask, pcd_cam, depth_scale, depth_trunc
            )

            pose, source, target, tracker_metrics = self.tracker.update(pcd_cam, raw_corres)

            if isinstance(tracker_metrics, dict):
                metrics.update({k: tracker_metrics[k] for k in ("fitness", "rmse") if k in tracker_metrics})

            self._update_viewer(pose, source, target, metrics["fitness"], metrics["rmse"])
            metrics["success"] = True

        except Exception as exc:
            logger.error("Update failed: %s", exc)
            pose = self.get_pose()
            metrics["success"] = False

        t1 = time.time()
        metrics["processing_time"] = t1 - t0
        if self._last_update_t > 0:
            metrics["frame_rate"] = 1.0 / max(t1 - self._last_update_t, 1e-6)
        self._last_update_t = t1

        return ObjectPoseResult(pose_matrix=pose, extras=metrics)

    def reset(self) -> None:
        self.tracker.reset()
        self._last_update_t = 0.0
