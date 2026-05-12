"""
Multi-view 3D reconstruction of static objects from RGB-D frames + robot poses.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.distance import cdist


class StaticObjectReconstructor:
    """
    Reconstruct a 3D model of a static object from multiple viewpoints.

    Pipeline: load_dataset() → reconstruct() → save_reconstruction()
    """

    def __init__(
        self,
        camera_to_hand_transform: np.ndarray,
        camera_params: Optional[Tuple[float, float, float, float]] = None,
        depth_range: Tuple[float, float] = (0.1, 2.0),
        voxel_size: float = 0.005,
        use_icp: bool = True,
        icp_threshold: float = 0.001,
        icp_max_iterations: int = 100,
    ) -> None:
        self.camera_to_hand = camera_to_hand_transform
        self.depth_range = depth_range
        self.voxel_size = voxel_size
        self.use_icp = use_icp
        self.icp_threshold = icp_threshold
        self.icp_max_iterations = icp_max_iterations

        if camera_params is None:
            self.camera_params = (390.51531982421875, 390.0406188964844,
                                  322.2947082519531, 241.6481475830078)
        else:
            self.camera_params = camera_params

        self.robot_poses: List = []
        self.point_clouds: List[o3d.geometry.PointCloud] = []
        self.full_pcds: List[o3d.geometry.PointCloud] = []
        self.combined_pcd: Optional[o3d.geometry.PointCloud] = None
        self.mesh: Optional[o3d.geometry.TriangleMesh] = None
        self.icp_transformations: List[np.ndarray] = []

    # ── I/O helpers ──────────────────────────────────────────────────────────

    def load_json(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, "r") as f:
            return json.load(f)

    def load_depth_image(self, file_path: str) -> Optional[np.ndarray]:
        try:
            img = cv2.imread(file_path, cv2.IMREAD_ANYDEPTH)
            return None if img is None else img / 10000.0
        except Exception as e:
            print(f"Error loading depth image {file_path}: {e}")
            return None

    def load_color_image(self, file_path: str) -> Optional[np.ndarray]:
        try:
            img = cv2.imread(file_path, cv2.IMREAD_COLOR)
            return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading color image {file_path}: {e}")
            return None

    def load_mask_image(self, file_path: str) -> Optional[np.ndarray]:
        try:
            return cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        except Exception as e:
            print(f"Warning: Could not load mask {file_path}: {e}")
            return None

    # ── Geometry ──────────────────────────────────────────────────────────────

    def depth_to_pointcloud(
        self,
        depth_image: np.ndarray,
        color_image: Optional[np.ndarray] = None,
        mask_image: Optional[np.ndarray] = None,
        apply_mask: bool = True,
    ) -> o3d.geometry.PointCloud:
        h, w = depth_image.shape
        fx, fy, cx, cy = self.camera_params

        x, y = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_image.copy()
        valid_mask = (z > self.depth_range[0]) & (z < self.depth_range[1])

        z = cv2.bilateralFilter(z.astype(np.float32), d=9, sigmaColor=0.2, sigmaSpace=0.2)

        if mask_image is not None and apply_mask:
            valid_mask = valid_mask & (mask_image > 0)

        z = np.where(valid_mask, z, 0)
        x3d = (x - cx) * z / fx
        y3d = (y - cy) * z / fy

        points = np.stack((x3d[valid_mask], y3d[valid_mask], z[valid_mask]), axis=-1)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        if color_image is not None:
            pcd.colors = o3d.utility.Vector3dVector(color_image[valid_mask] / 255.0)

        return pcd

    def get_robot_to_camera_transform(self, robot_pose: Union[Dict, np.ndarray]) -> np.ndarray:
        if isinstance(robot_pose, dict):
            T = np.eye(4)
            T[:3, :3] = np.array(robot_pose["rotation_matrix"])
            T[:3, 3] = np.array(robot_pose["translation"])
        else:
            T = robot_pose
        return np.linalg.inv(self.camera_to_hand) @ np.linalg.inv(T)

    def transform_to_robot_frame(
        self,
        pcd: o3d.geometry.PointCloud,
        robot_pose: Union[Dict, np.ndarray],
    ) -> o3d.geometry.PointCloud:
        T_cam_to_robot = np.linalg.inv(self.get_robot_to_camera_transform(robot_pose))
        return pcd.transform(T_cam_to_robot)

    # ── Dataset loading ───────────────────────────────────────────────────────

    def load_dataset(self, directory_path: str, mask_subdir: str = "sam2-vid_output") -> None:
        print(f"=== LOADING DATASET FROM {directory_path} ===")

        json_files = sorted(
            os.path.join(root, f)
            for root, _, files in os.walk(directory_path)
            for f in files
            if f.endswith(".json") and f.startswith("metadata_")
        )
        if not json_files:
            raise FileNotFoundError("No metadata JSON files found")

        json_data = [self.load_json(f) for f in json_files]
        self.robot_poses = [d["robot_cartesian_pose"] for d in json_data if "robot_cartesian_pose" in d]
        print(f"Loaded {len(self.robot_poses)} robot poses")

        depth_dir = os.path.join(directory_path, "depth")
        color_dir = os.path.join(directory_path, "rgb")
        mask_dir  = os.path.join(directory_path, mask_subdir)

        if not os.path.exists(depth_dir):
            raise FileNotFoundError(f"Depth directory not found: {depth_dir}")
        if not os.path.exists(color_dir):
            raise FileNotFoundError(f"Color directory not found: {color_dir}")

        depth_files = sorted(f for f in os.listdir(depth_dir) if f.endswith(".png"))
        print(f"Found {len(depth_files)} depth images")

        self.full_pcds = []
        self.point_clouds = []

        for i, fname in enumerate(depth_files):
            if i >= len(self.robot_poses):
                print(f"Warning: More images than robot poses. Stopping at {i}")
                break

            depth = self.load_depth_image(os.path.join(depth_dir, fname))
            color = self.load_color_image(os.path.join(color_dir, fname.replace("depth", "rgb")))
            mask  = self.load_mask_image(os.path.join(mask_dir, fname.replace("depth", "mask_rgb")))

            if depth is None:
                print(f"Warning: Failed to load depth {fname}")
                continue

            pcd_full = self.depth_to_pointcloud(depth, color, mask, apply_mask=False)
            if len(pcd_full.points) == 0:
                continue
            self.full_pcds.append(self.transform_to_robot_frame(pcd_full, self.robot_poses[i]))

            pcd_masked = self.depth_to_pointcloud(depth, color, mask, apply_mask=True)
            if len(pcd_masked.points) > 0:
                self.point_clouds.append(self.transform_to_robot_frame(pcd_masked, self.robot_poses[i]))

            if (i + 1) % 8 == 0:
                print(f"Processed {i + 1}/{len(depth_files)} images")

        print(f"Loaded {len(self.full_pcds)} full PCDs, {len(self.point_clouds)} masked PCDs")

    # ── ICP registration ──────────────────────────────────────────────────────

    def apply_icp_registration(self, reference_idx: int = 0) -> List[np.ndarray]:
        if not self.full_pcds:
            raise ValueError("No point clouds loaded for ICP registration")
        print("\n=== APPLYING ICP REGISTRATION ===")

        reference_idx = min(reference_idx, len(self.full_pcds) - 1)
        ref = self.full_pcds[reference_idx]
        ref.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))

        ref_down = ref.voxel_down_sample(self.voxel_size * 3 if len(ref.points) > 10000 else self.voxel_size * 2)
        ref_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
        ref_down.orient_normals_consistent_tangent_plane(k=10)

        self.icp_transformations = [np.eye(4)]
        aligned = [ref]

        for i, pcd in enumerate(self.full_pcds):
            if i == reference_idx:
                continue
            print(f"Aligning point cloud {i} ({len(pcd.points)} points)...")
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))

            src_down = pcd.voxel_down_sample(self.voxel_size * 3 if len(pcd.points) > 10000 else self.voxel_size * 2)
            src_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
            src_down.orient_normals_consistent_tangent_plane(k=10)

            reg = o3d.pipelines.registration.registration_icp(
                src_down, ref_down, self.icp_threshold * 5, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=1e-8, relative_rmse=1e-8, max_iteration=30),
            )
            print(f"  Fitness: {reg.fitness:.4f}, RMSE: {reg.inlier_rmse:.6f}")

            src_copy = o3d.geometry.PointCloud(pcd)
            aligned.append(src_copy.transform(reg.transformation))
            self.icp_transformations.append(reg.transformation)

        self.full_pcds = aligned
        print(f"ICP registration completed for {len(self.full_pcds)} point clouds")
        return self.icp_transformations

    # ── Reconstruction ────────────────────────────────────────────────────────

    def reconstruct(
        self,
        apply_filtering: bool = True,
        create_mesh: bool = True,
    ) -> o3d.geometry.PointCloud:
        if not self.point_clouds or not self.full_pcds:
            raise ValueError("No point clouds loaded. Call load_dataset() first.")
        print("\n=== RECONSTRUCTING 3D MODEL ===")

        if self.use_icp and len(self.full_pcds) > 1:
            self.apply_icp_registration()
            if len(self.icp_transformations) == len(self.point_clouds):
                for i in range(1, len(self.point_clouds)):
                    self.point_clouds[i] = self.point_clouds[i].transform(self.icp_transformations[i])

        self.combined_pcd = o3d.geometry.PointCloud()
        for pcd in self.point_clouds:
            self.combined_pcd += pcd

        if apply_filtering:
            if self.voxel_size > 0:
                before = len(self.combined_pcd.points)
                self.combined_pcd = self.combined_pcd.voxel_down_sample(self.voxel_size)
                print(f"Voxel filter: {before} → {len(self.combined_pcd.points)} points")

            self.combined_pcd, _ = self.combined_pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.0)
            self.combined_pcd, _ = self.combined_pcd.remove_radius_outlier(nb_points=50, radius=self.voxel_size * 3)

        print(f"Final point cloud: {len(self.combined_pcd.points)} points")

        if create_mesh:
            self.create_mesh()
            self.apply_texture_mapping()

        return self.combined_pcd

    def create_mesh(
        self,
        method: str = "poisson",
        poisson_depth: int = 9,
        smooth_iterations: int = 5,
    ) -> o3d.geometry.TriangleMesh:
        if self.combined_pcd is None:
            raise ValueError("No combined point cloud. Call reconstruct() first.")
        print(f"\n=== CREATING MESH ({method.upper()}) ===")

        if not self.combined_pcd.has_normals():
            self.combined_pcd.estimate_normals()
            self.combined_pcd.orient_normals_consistent_tangent_plane(100)

        if method == "poisson":
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                self.combined_pcd, depth=poisson_depth)
            densities = np.asarray(densities)
            mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.1))
        elif method == "ball_pivoting":
            avg_dist = np.mean(self.combined_pcd.compute_nearest_neighbor_distance())
            radii = [avg_dist, avg_dist * 2, avg_dist * 4]
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                self.combined_pcd, o3d.utility.DoubleVector(radii))
        else:
            raise ValueError("method must be 'poisson' or 'ball_pivoting'")

        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()

        if smooth_iterations > 0:
            mesh = mesh.filter_smooth_laplacian(number_of_iterations=smooth_iterations)
        mesh.compute_vertex_normals()

        self.mesh = mesh
        print(f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        return mesh

    def apply_texture_mapping(self) -> o3d.geometry.TriangleMesh:
        if self.mesh is None:
            raise ValueError("No mesh. Call create_mesh() first.")
        if not self.combined_pcd.has_colors():
            return self.mesh

        mesh_verts = np.asarray(self.mesh.vertices)
        pcd_pts    = np.asarray(self.combined_pcd.points)
        pcd_colors = np.asarray(self.combined_pcd.colors)

        closest = np.argmin(cdist(mesh_verts, pcd_pts), axis=1)
        vertex_colors = pcd_colors[closest]
        vertex_colors = self._smooth_vertex_colors(vertex_colors, iterations=3)
        self.mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
        return self.mesh

    def _smooth_vertex_colors(self, colors: np.ndarray, iterations: int = 3) -> np.ndarray:
        if self.mesh is None:
            return colors
        triangles = np.asarray(self.mesh.triangles)
        smoothed = colors.copy()
        for _ in range(iterations):
            new = smoothed.copy()
            for tri in triangles:
                for i in range(3):
                    v = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
                    new[v[0]] = (smoothed[v[0]] + smoothed[v[1]] + smoothed[v[2]]) / 3
            smoothed = new
        return smoothed

    # ── Output ────────────────────────────────────────────────────────────────

    def save_reconstruction(self, filepath: str, save_mesh: bool = True) -> None:
        if save_mesh and self.mesh is not None:
            ok = o3d.io.write_triangle_mesh(filepath, self.mesh)
        else:
            if self.combined_pcd is None:
                raise ValueError("No reconstruction. Call reconstruct() first.")
            ok = o3d.io.write_point_cloud(filepath, self.combined_pcd)
        print(f"{'Saved' if ok else 'Failed to save'} → {filepath}")

    def get_reconstruction_stats(self) -> Dict[str, Any]:
        if self.combined_pcd is None:
            raise ValueError("No reconstruction. Call reconstruct() first.")
        pts = np.asarray(self.combined_pcd.points)
        return {
            "num_points":       len(pts),
            "num_viewpoints":   len(self.point_clouds),
            "bbox_min":         pts.min(axis=0).tolist(),
            "bbox_max":         pts.max(axis=0).tolist(),
            "centroid":         pts.mean(axis=0).tolist(),
            "has_colors":       self.combined_pcd.has_colors(),
            "icp_applied":      self.use_icp and len(self.icp_transformations) > 0,
            "has_mesh":         self.mesh is not None,
            "mesh_vertices":    len(self.mesh.vertices) if self.mesh else 0,
            "mesh_triangles":   len(self.mesh.triangles) if self.mesh else 0,
        }

    def visualize(
        self,
        show_coordinate_frame: bool = True,
        show_mesh: bool = True,
        show_pointcloud: bool = False,
        window_name: str = "3D Reconstruction",
    ) -> None:
        geoms = []
        if show_mesh and self.mesh is not None:
            geoms.append(self.mesh)
        if show_pointcloud or (show_mesh and self.mesh is None):
            if self.combined_pcd is None:
                raise ValueError("No reconstruction. Call reconstruct() first.")
            geoms.append(self.combined_pcd)
        if not geoms:
            raise ValueError("Enable show_mesh or show_pointcloud.")
        if show_coordinate_frame:
            geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1))
        o3d.visualization.draw_geometries(geoms, window_name=window_name, width=1200, height=800)

    def analyze_robot_poses(self) -> Tuple[np.ndarray, float]:
        if not self.robot_poses:
            raise ValueError("No robot poses loaded")
        positions = []
        for pose in self.robot_poses:
            if isinstance(pose, dict):
                positions.append(np.array(pose["translation"]))
            else:
                positions.append(pose[:3, 3])
        positions = np.array(positions)
        center = positions.mean(axis=0)
        radius = np.mean(np.linalg.norm(positions - center, axis=1))
        return center, radius
