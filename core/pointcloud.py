from __future__ import annotations

import numpy as np
import open3d as o3d
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Intrinsics
# ---------------------------------------------------------------------------

def make_o3d_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> o3d.camera.PinholeCameraIntrinsic:
    """Construct an Open3D pinhole-camera intrinsic."""
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(width, height, fx, fy, cx, cy)
    return intr


# ---------------------------------------------------------------------------
# RGBD / point cloud conversion
# ---------------------------------------------------------------------------

def depth_color_mask_to_rgbd(
    color: np.ndarray,
    depth: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
) -> Optional[o3d.geometry.RGBDImage]:
    """
    Convert masked RGB-D NumPy arrays → Open3D RGBDImage.

    Args:
        color: HxWx3 uint8 (preferred) or float in [0,255]/[0,1].
        depth: HxW float32 meters or uint16 depth units (e.g., mm).
        mask:  HxW boolean or uint8/uint16 mask (nonzero=keep).
        depth_scale: Units-per-meter when depth is uint16 (e.g., 1000 for mm).
        depth_trunc: Truncate depths beyond this value (meters).

    Returns:
        Open3D RGBDImage, or None if no usable pixels.
    """
    if color.ndim != 3 or color.shape[2] != 3:
        raise ValueError(f"color must be HxWx3, got shape {color.shape}")
    if depth.ndim != 2:
        raise ValueError(f"depth must be HxW, got shape {depth.shape}")
    if color.shape[:2] != depth.shape:
        raise ValueError("color and depth spatial dims must match")

    H, W = depth.shape

    if mask is None:
        logger.warning("No mask provided, will not 3D reconstruct.")
        return None
    if mask.shape != depth.shape:
        raise ValueError("mask must be HxW matching depth")

    mask_bool = mask.astype(bool)

    def erode1(m: np.ndarray) -> np.ndarray:
        padded = np.pad(m, 1, mode="constant", constant_values=False)
        return (
            padded[0:H,   0:W]   & padded[0:H,   1:W+1] & padded[0:H,   2:W+2] &
            padded[1:H+1, 0:W]   & padded[1:H+1, 1:W+1] & padded[1:H+1, 2:W+2] &
            padded[2:H+2, 0:W]   & padded[2:H+2, 1:W+1] & padded[2:H+2, 2:W+2]
        )

    mask_eroded = erode1(mask_bool)
    color_masked = np.where(mask_eroded[..., None], color, 0)
    depth_masked = np.where(mask_eroded, depth, 0)

    if np.count_nonzero(mask_eroded) < 32:
        logger.warning("Masked region too small; skipping RGB-D creation.")
        return None

    depth_m = depth_masked.astype(np.float32) / float(depth_scale)
    invalid = (depth_m <= 0) | ~np.isfinite(depth_m)

    def infill_small_holes(d: np.ndarray, invalid_mask: np.ndarray, passes: int = 4) -> np.ndarray:
        d_filled = d.copy()
        inv = invalid_mask.copy()
        for _ in range(passes):
            if not inv.any():
                break
            sumv = np.zeros_like(d_filled)
            cntv = np.zeros_like(d_filled, dtype=np.uint16)
            for shift, axis in [(-1, 0), (1, 0), (-1, 1), (1, 1)]:
                v = np.roll(d_filled, shift, axis=axis)
                m_valid = np.roll(~inv, shift, axis=axis)
                sumv[m_valid] += v[m_valid]
                cntv[m_valid] += 1
            can_fill = inv & (cntv > 0)
            d_filled[can_fill] = (sumv[can_fill] / cntv[can_fill]).astype(np.float32)
            inv = (d_filled <= 0) | ~np.isfinite(d_filled)
        return d_filled

    depth_m = infill_small_holes(depth_m, invalid, passes=4)

    if depth_trunc is not None and depth_trunc > 0:
        depth_m = np.minimum(depth_m, float(depth_trunc))
    depth_m[~np.isfinite(depth_m)] = 0.0
    depth_m[depth_m < 0] = 0.0

    if color_masked.dtype != np.uint8:
        if color_masked.dtype.kind == "f":
            c = color_masked
            if c.max() <= 1.01:
                c = c * 255.0
            color_u8 = np.clip(np.rint(c), 0, 255).astype(np.uint8, order="C")
        else:
            color_u8 = np.clip(color_masked, 0, 255).astype(np.uint8, order="C")
    else:
        color_u8 = np.ascontiguousarray(color_masked)

    color_o3d = o3d.geometry.Image(color_u8)
    depth_o3d = o3d.geometry.Image(depth_m.astype(np.float32, copy=False))

    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d,
        depth_o3d,
        depth_scale=1.0,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )


def twodpixels_to_pcd_indices(
    correspondences,
    depth: np.ndarray,
    mask: Optional[np.ndarray],
    intr: o3d.camera.PinholeCameraIntrinsic,
    cam2robot: np.ndarray,
    pcd_robot: o3d.geometry.PointCloud,
    *,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
    radius: Optional[float] = None,
):
    """Map 2D pixel correspondences to indices in an existing robot-frame point cloud."""
    H, W = depth.shape[:2]
    fx, fy = intr.get_focal_length()
    cx, cy = intr.get_principal_point()

    coords = np.asarray(correspondences, dtype=np.int64).squeeze()
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("correspondences must be iterable of (x, y)")

    xs, ys = coords[:, 0], coords[:, 1]
    inside = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)

    z_raw = np.zeros(xs.shape, dtype=np.float32)
    z_raw[inside] = depth[ys[inside], xs[inside]].astype(np.float32)
    Zm = z_raw / float(depth_scale)

    if mask is None:
        in_mask = np.ones_like(inside, dtype=bool)
    else:
        in_mask = np.zeros_like(inside, dtype=bool)
        in_mask[inside] = mask[ys[inside], xs[inside]]

    has_depth = Zm > 0
    within_trunc = Zm <= float(depth_trunc) if depth_trunc is not None else np.ones_like(Zm, bool)
    valid = inside & in_mask & has_depth & within_trunc

    X = np.full(xs.shape, np.nan, dtype=np.float32)
    Y = np.full(xs.shape, np.nan, dtype=np.float32)
    Z = np.full(xs.shape, np.nan, dtype=np.float32)
    xv, yv, Zv = xs[valid].astype(np.float32), ys[valid].astype(np.float32), Zm[valid]
    X[valid] = (xv - cx) / fx * Zv
    Y[valid] = (yv - cy) / fy * Zv
    Z[valid] = Zv
    pts_cam = np.stack([X, Y, Z], axis=1)

    pts_robot = np.full_like(pts_cam, np.nan, dtype=np.float32)
    if np.any(valid):
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4x4")
        hv = np.concatenate([pts_cam[valid], np.ones((valid.sum(), 1), dtype=np.float32)], axis=1)
        pts_robot[valid] = (cam2robot @ hv.T).T[:, :3]

    idxs = np.full((coords.shape[0],), -1, dtype=np.int64)
    dists = np.full((coords.shape[0],), np.inf, dtype=np.float64)

    if len(pcd_robot.points) > 0:
        kdt = o3d.geometry.KDTreeFlann(pcd_robot)
        for i, ok in enumerate(valid):
            if not ok:
                continue
            q = pts_robot[i].astype(np.float64)
            if not np.all(np.isfinite(q)):
                continue
            if radius is None:
                k, ind, d2 = kdt.search_knn_vector_3d(q, 1)
            else:
                k, ind, d2 = kdt.search_radius_vector_3d(q, float(radius))
            if k > 0:
                j = 0 if radius is None else int(np.argmin(d2))
                idxs[i] = ind[j]
                dists[i] = d2[j]

    return idxs, pts_robot, valid, dists


def point_cloud_info(pcd: o3d.geometry.PointCloud, logger, display: bool = False):
    """Extract x/y/z coordinate arrays from a point cloud, optionally visualise."""
    points = np.asarray(pcd.points)
    xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]

    if display:
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(pcd)
        ctr = vis.get_view_control()
        ctr.set_up([0, 0, 1])
        ctr.set_front([1, 0, 0])
        vis.run()
        vis.destroy_window()
        logger.info(f"z min {np.min(zs)}  max {np.max(zs)}")
        logger.info(f"x min {np.min(xs)}  max {np.max(xs)}")
        logger.info(f"y min {np.min(ys)}  max {np.max(ys)}")

    return xs, ys, zs


def rgbd_to_pcd(
    intrinsics: np.ndarray,
    resolution,
    im: Optional[np.ndarray],
    dep_im: np.ndarray,
    extrinsic: np.ndarray,
    logger,
    display: bool = False,
) -> o3d.geometry.PointCloud:
    """Convert RGB-D images to a point cloud using camera intrinsics and extrinsics."""
    phc = o3d.camera.PinholeCameraIntrinsic()
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    width, height = resolution[0], resolution[1]
    phc.set_intrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)

    dep = o3d.geometry.Image(dep_im.astype(np.float32))
    if im is not None:
        rgb = o3d.geometry.Image(im.astype(np.uint8))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb, dep, convert_rgb_to_intensity=False, depth_scale=1.0
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, phc, extrinsic, project_valid_depth_only=True
        )
    else:
        pcd = o3d.geometry.PointCloud.create_from_depth_image(
            dep, phc, extrinsic, project_valid_depth_only=True
        )

    point_cloud_info(pcd, logger, display)
    return pcd
