"""
Shared utilities for SAM3D offline inference and post-processing scripts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator, Optional, Set, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch
import trimesh
from omegaconf import OmegaConf

from core.pointcloud import make_o3d_intrinsics
from perception.base import ObjectPoseResult

# ── Camera helpers ────────────────────────────────────────────────────────────

_CAM_DIR_PREFIX = {
    "orbbec": "orbbec",
    "rs_D405": "rsD405",
    "rs_D435": "rsD435",
}

_DEPTH_SCALE = {
    "orbbec": 1000.0,
    "rs_D405": 10000.0,
    "rs_D435": 1000.0,
}

_DEFAULT_CFG_PATH = (
    Path(__file__).parents[3] / "collection" / "config" / "interactive_controller_cfg.yaml"
)


def cam_dir_prefix(cam: str) -> str:
    return _CAM_DIR_PREFIX[cam]


def depth_scale_for(cam: str) -> float:
    return _DEPTH_SCALE[cam]


def load_intrinsics(cam: str, cfg_path: Optional[Path] = None) -> o3d.camera.PinholeCameraIntrinsic:
    cfg = OmegaConf.load(cfg_path or _DEFAULT_CFG_PATH)
    intr = cfg.CAMERA_INTRINSICS[cam]
    return make_o3d_intrinsics(intr.fx, intr.fy, intr.cx, intr.cy, int(intr.cx * 2), int(intr.cy * 2))


# ── Frame I/O ─────────────────────────────────────────────────────────────────

def to_numpy(x: Any) -> Any:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else x


def read_rgb(path: str, cam: str) -> Optional[np.ndarray]:
    """Read an RGB image. rs_D405 frames skip BGR→RGB conversion (data collection quirk)."""
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    # rs_D405 frames were written via cv2.imwrite on raw BGR buffers, so imread's
    # BGR interpretation already yields correct RGB — no conversion needed.
    if cam == "rs_D405":
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> Optional[np.ndarray]:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (img > 0) if img is not None else None


# ── Recording discovery ───────────────────────────────────────────────────────

def find_extracted_dirs(root: str) -> Iterator[str]:
    """Walk a data root and yield all extracted_* subdirectories."""
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


def load_best_frame_idx(base_dir: str, cam: str) -> Optional[int]:
    """Read best_frames.json and return the clearest-view frame index for cam."""
    json_path = os.path.join(base_dir, "best_frame_per_camera", "best_frames.json")
    if not os.path.exists(json_path):
        return None
    with open(json_path) as f:
        data = json.load(f)
    entry = data.get(cam)
    return entry["frame_idx"] if entry else None


# ── Quality filtering ─────────────────────────────────────────────────────────

def frame_passes_quality(
    mask: np.ndarray,
    depth_z: np.ndarray,
    min_mask_pixels: int = 50,
    min_valid_depth: int = 20,
) -> bool:
    if np.count_nonzero(mask) < min_mask_pixels:
        return False
    if np.count_nonzero(mask & (depth_z > 0)) < min_valid_depth:
        return False
    return True


# ── Output savers ─────────────────────────────────────────────────────────────

def save_frame_npy(
    path: str,
    cam: str,
    result: ObjectPoseResult,
    strip_keys: Optional[Set[str]] = None,
) -> None:
    """Save {cam: dict} per-frame .npy from an ObjectPoseResult."""
    save_dict = {k: v for k, v in result.extras.items() if not strip_keys or k not in strip_keys}
    save_dict["pose_matrix"] = result.pose_matrix
    np.save(path, {cam: save_dict})


def mesh_to_trimesh(mesh_data: Any, scale: Optional[Any] = None) -> trimesh.Trimesh:
    """Convert a SAM3D mesh object to a trimesh.Trimesh with vertex colors."""
    vertices = to_numpy(mesh_data.vertices)
    faces = to_numpy(mesh_data.faces if hasattr(mesh_data, "faces") else mesh_data.triangles)
    colors = None
    if hasattr(mesh_data, "vertex_attrs") and mesh_data.vertex_attrs is not None:
        colors = to_numpy(mesh_data.vertex_attrs)
        if colors.dtype.kind == "f":
            colors = (colors[:, :3] * 255).clip(0, 255).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)
    if scale is not None:
        s = to_numpy(scale)
        mesh.apply_scale(float(s) if s.size == 1 else s.flatten()[:3])
    return mesh


def save_colored_mesh(out_dir: str, result: ObjectPoseResult) -> None:
    """Export the SAM3D mesh (with vertex colors) to mesh.ply in out_dir."""
    mesh_list = result.mesh
    if not mesh_list:
        return
    scale = result.extras.get("scale")
    tri = mesh_to_trimesh(mesh_list[0], scale=scale)
    tri.export(os.path.join(out_dir, "mesh.ply"))


def save_pose_npz(out_dir: str, result: ObjectPoseResult) -> None:
    """Save translation/rotation/scale from result.extras to pose.npz."""
    keys = ("translation", "rotation", "scale")
    pose_dict = {k: result.extras[k] for k in keys if k in result.extras}
    if pose_dict:
        np.savez_compressed(os.path.join(out_dir, "pose.npz"), **pose_dict)


def save_pointcloud(
    out_dir: str,
    depth: np.ndarray,
    mask: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    depth_scale: float,
    depth_trunc: float = 3.0,
) -> None:
    """Save a depth+mask point cloud as pointcloud.ply."""
    z = depth.astype(np.float32) / depth_scale
    z[(~np.isfinite(z)) | (z <= 0) | (z > depth_trunc)] = 0.0
    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    pts[~mask | (z == 0)] = np.nan
    valid = pts.reshape(-1, 3)
    valid = valid[~np.isnan(valid).any(axis=1)]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid)
    o3d.io.write_point_cloud(os.path.join(out_dir, "pointcloud.ply"), pcd)
