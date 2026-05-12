from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
import open3d as o3d


class ContinuousO3DViewer:
    """Live Open3D viewer for ICP pose tracking — shows reference and observation PCDs."""

    def __init__(self, window_name: str = "Pose Tracker") -> None:
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name=window_name, visible=True)
        self._ref_geom = o3d.geometry.PointCloud()
        self._obs_geom = o3d.geometry.PointCloud()
        self._ref_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        self._ref_pcd_original: Optional[o3d.geometry.PointCloud] = None
        self._ref_colors: Optional[np.ndarray] = None
        self._obs_colors: Optional[np.ndarray] = None
        self._geometries_added = False
        self._obs_added = False
        self._ref_initialized = False
        self._obs_initialized = False

    def init_reference(self, ref_pcd: o3d.geometry.PointCloud) -> None:
        self._ref_pcd_original = copy.deepcopy(ref_pcd)
        n = len(self._ref_pcd_original.points)
        self._ref_colors = np.tile([0.0, 1.0, 0.0], (n, 1))
        self._ref_geom.points = self._ref_pcd_original.points
        self._ref_geom.colors = o3d.utility.Vector3dVector(self._ref_colors)
        if not self._geometries_added:
            self.vis.add_geometry(self._ref_geom)
            self.vis.add_geometry(self._ref_axis)
            self._geometries_added = True
        self._tick()

    def init_observation(self, obs_pcd: o3d.geometry.PointCloud) -> None:
        n = len(obs_pcd.points)
        self._obs_colors = np.tile([1.0, 0.5, 0.0], (n, 1))
        self._obs_geom.points = obs_pcd.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(self._obs_colors)
        if not self._obs_added:
            self.vis.add_geometry(self._obs_geom)
            self._obs_added = True
        self._tick()

    def update_reference(self, pose: np.ndarray) -> None:
        if self._ref_pcd_original is None:
            return
        transform = pose.copy()
        transform[:3, 3] = 0
        ref_t = copy.deepcopy(self._ref_pcd_original)
        ref_t.transform(transform)
        self._ref_geom.points = ref_t.points
        self._ref_geom.colors = o3d.utility.Vector3dVector(self._ref_colors)
        self._ref_axis.clear()
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        axis.transform(transform)
        self._ref_axis += axis
        self.vis.update_geometry(self._ref_geom)
        self.vis.update_geometry(self._ref_axis)
        self._tick()

    def update_observation(self, obs_pcd: o3d.geometry.PointCloud) -> None:
        n = len(obs_pcd.points)
        if self._obs_colors is None or len(self._obs_colors) != n:
            self._obs_colors = np.tile([1.0, 0.5, 0.0], (n, 1))
        self._obs_geom.points = obs_pcd.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(self._obs_colors)
        if not self._obs_added:
            self.vis.add_geometry(self._obs_geom)
            self._obs_added = True
        self.vis.update_geometry(self._obs_geom)
        self._tick()

    def close(self) -> None:
        self.vis.destroy_window()

    def _tick(self) -> None:
        self.vis.poll_events()
        self.vis.update_renderer()


def pick_reference_indices(
    geom: o3d.geometry.Geometry,
    window_title: str = "Pick target points (Shift+Click) — press Q when done",
    sample_points: int = 300_000,
) -> np.ndarray:
    """
    Open an interactive window to pick point indices on a geometry.

    Accepts TriangleMesh (sampled to PCD) or PointCloud directly.
    Returns int32 array of picked indices in pick order.
    """
    if isinstance(geom, o3d.geometry.TriangleMesh):
        pcd = geom.sample_points_uniformly(sample_points=sample_points)
    elif isinstance(geom, o3d.geometry.PointCloud):
        pcd = geom
    else:
        raise TypeError("Geometry must be TriangleMesh or PointCloud")

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_title)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    return np.asarray(vis.get_picked_points(), dtype=np.int32)
