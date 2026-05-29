from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

import logging
import numpy as np
import open3d as o3d

from perception.base import PoseTrackerInterface

logger = logging.getLogger(__name__)

STABLE_CONFIG: Dict[str, Any] = {
    "voxel_size": 0.003,
    "icp_threshold": 0.02,
    "downsample": True,
    "min_points": 200,
    "min_fitness": 0.65,
    "max_rmse_multiplier": 2.0,
}


class OnlinePoseTracker(PoseTrackerInterface):
    """Incremental ICP-based pose tracker (base class)."""

    def __init__(
        self,
        voxel_size: float = STABLE_CONFIG["voxel_size"],
        icp_threshold: float = STABLE_CONFIG["icp_threshold"],
        downsample: bool = STABLE_CONFIG["downsample"],
        icp_method: o3d.pipelines.registration.TransformationEstimation
        | None = o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        **_: Any,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.icp_threshold = float(icp_threshold)
        self.downsample = bool(downsample)
        self.icp_method = icp_method
        self.min_points = int(STABLE_CONFIG["min_points"])
        self.min_fitness = float(STABLE_CONFIG["min_fitness"])
        self.max_rmse_multiplier = float(STABLE_CONFIG["max_rmse_multiplier"])
        self.current_pose = np.eye(4, dtype=np.float32)
        self.trajectory: List[np.ndarray] = [self.current_pose.copy()]
        self.is_initialized = False
        self.failed_registrations = 0

    # ── helpers ──────────────────────────────────────────────────────────────

    def _preprocess(self, pcd: o3d.geometry.PointCloud) -> Optional[o3d.geometry.PointCloud]:
        if pcd is None or len(pcd.points) == 0:
            return None
        out = pcd.voxel_down_sample(self.voxel_size) if self.downsample else pcd
        if len(out.points) < self.min_points:
            return None
        if not out.has_normals():
            out.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 3.0, max_nn=50
                )
            )
        return out

    def _register(
        self,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud,
        *,
        raw_corres: Optional[np.ndarray] = None,
        init: Optional[np.ndarray] = None,
    ):
        src_center = source.get_center()
        tgt_center = target.get_center()
        source.translate(-src_center)
        target.translate(-tgt_center)

        if raw_corres is not None:
            n_src = np.asarray(source.points).shape[0]
            n_tgt = np.asarray(target.points).shape[0]
            if raw_corres[:, 1].max() >= n_tgt or raw_corres[:, 0].max() >= n_src:
                logger.warning("Invalid correspondence indices.")
                return None
            corres = o3d.utility.Vector2iVector(np.asarray(raw_corres, dtype=np.int32))
            reg = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                source, target, corres, self.icp_threshold, self.icp_method
            )
        else:
            init_pose = np.linalg.inv(self.current_pose if init is None else init)
            init_pose[:3, 3] = 0.0
            reg = o3d.pipelines.registration.registration_icp(
                source, target, self.icp_threshold, init_pose, self.icp_method,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
            )

        R_mat = reg.transformation[:3, :3]
        t = reg.transformation[:3, 3]
        T = np.eye(4)
        T[:3, :3] = R_mat
        T[:3, 3] = t + tgt_center - R_mat @ src_center
        return reg, T

    def _quality_ok(self, fitness: float, rmse: float, n_src: int, n_tgt: int) -> bool:
        if fitness < self.min_fitness:
            return False
        if rmse > (self.icp_threshold * self.max_rmse_multiplier):
            return False
        if fitness * min(n_src, n_tgt) < self.min_points:
            return False
        return True

    # ── PoseTrackerInterface ──────────────────────────────────────────────────

    def update(self, observation: Any, **kwargs: Any) -> np.ndarray:
        """Override in subclass."""
        raise NotImplementedError

    def reset(self) -> None:
        self.current_pose = np.eye(4, dtype=np.float32)
        self.trajectory = [self.current_pose.copy()]
        self.is_initialized = False
        self.failed_registrations = 0


class SingleObjectPoseTracker(OnlinePoseTracker):
    """ICP tracker against a fixed known-geometry target (mesh or PCD)."""

    def __init__(
        self,
        target: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
        *,
        sample_points: int = 300_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(target, o3d.geometry.TriangleMesh):
            target = target.sample_points_uniformly(sample_points)
        self.target_pcd = self._preprocess(target)
        if not self.target_pcd.has_normals():
            self.target_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 2.0, max_nn=30
                )
            )

    def update(
        self,
        observation: o3d.geometry.PointCloud,
        raw_corres: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, o3d.geometry.PointCloud, o3d.geometry.PointCloud, Dict[str, Any]]:
        """Align source PCD → target; return (pose 4×4, src, tgt, metrics)."""
        src = observation
        if src is None or len(self.target_pcd.points) < self.min_points:
            metrics = {"success": False, "fitness": 0.0, "rmse": float("inf"),
                       "source_points": 0 if src is None else len(src.points),
                       "target_points": len(self.target_pcd.points)}
            return self.current_pose.copy(), observation, self.target_pcd, metrics

        try:
            reg, T = self._register(src, self.target_pcd, raw_corres=raw_corres)
            fitness = getattr(reg, "fitness", 0.0)
            rmse = getattr(reg, "inlier_rmse", float("inf"))
            ok = self._quality_ok(fitness, rmse, len(src.points), len(self.target_pcd.points))
            if ok:
                self.current_pose = np.linalg.inv(T).astype(np.float32)
                self.trajectory.append(self.current_pose.copy())
                self.is_initialized = True
                self.failed_registrations = 0
            else:
                self.failed_registrations += 1
            metrics = {"success": ok, "fitness": float(fitness), "rmse": float(rmse),
                       "failed_registrations": int(self.failed_registrations),
                       "source_points": len(src.points),
                       "target_points": len(self.target_pcd.points)}
            pose = self.current_pose.copy() if ok else np.eye(4, dtype=np.float32)
            return pose, src, self.target_pcd, metrics
        except Exception as e:
            logger.error(f"registration failed: {e}")
            self.failed_registrations += 1
            metrics = {"success": False, "fitness": 0.0, "rmse": float("inf"),
                       "failed_registrations": int(self.failed_registrations),
                       "source_points": len(src.points),
                       "target_points": len(self.target_pcd.points)}
            return np.eye(4, dtype=np.float32), src, self.target_pcd, metrics
