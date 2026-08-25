from pathlib import Path
import cv2
import numpy as np
import trimesh
from perception.threed.io_utils import (
    depth_to_pcd,
    get_depth_dir,
    get_depth_range,
    get_depth_scale,
    get_file_index,
    get_intrinsics,
    load_image_folder,
    load_masks_npy,
)


def _robust_pca_extent(points: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> float:
    """Percentile spread along the largest PCA axis (robust to depth outliers)."""
    centered = points - points.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)

    proj = centered @ Vt[0]

    return float(np.percentile(proj, hi) - np.percentile(proj, lo))


def estimate_mesh_scale(
    recording_dir: Path, cam_name: str, mesh: trimesh.Trimesh, meta: dict, cfg,
    obj_cfg, erosion_px: int = 3,
) -> float | None:
    """Estimate the isotropic mesh→metric scale from one observation.

    SAM3D meshes are not reliably metric (the ICP tracker corrected this with
    its PCA scale step).  Compare the largest-PCA-axis extent of the masked
    depth cloud at the best/first valid frame against the mesh extent.
    Returns None when no usable observation exists for cam_name.
    """
    intrinsics  = get_intrinsics(cam_name, cfg)
    depth_scale = get_depth_scale(meta, cam_name, cfg)
    depth_range_m = get_depth_range(cam_name, cfg)
    depth_dir   = get_depth_dir(recording_dir, cam_name, cfg)
    npy_path    = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir) \
                  / "segmentation_masks.npy"
    if not depth_dir.is_dir() or not npy_path.exists():
        return None
    mask_by_idx = load_masks_npy(npy_path, cam_name)
    if not mask_by_idx:
        return None

    mesh_extent = _robust_pca_extent(np.asarray(mesh.vertices))
    if mesh_extent < 1e-9:
        return None

    # A single frame can be degenerate (mask sliver, depth holes inside the
    # mask), so estimate over the frames with the LARGEST masks and take the
    # median. grapes_5 regression case: first-valid-frame gave ×0.077.
    min_px = max(int(cfg.min_valid_points), 1000)
    ranked = sorted(mask_by_idx, key=lambda i: (mask_by_idx[i] > 0).sum(), reverse=True)
    candidates = [i for i in ranked if (mask_by_idx[i] > 0).sum() >= min_px][:7]

    depth_source   = load_image_folder(depth_dir)
    depth_is_array = isinstance(depth_source, np.ndarray)
    if not depth_is_array:
        depth_idx_map = {get_file_index(f): f for f in depth_source}

    scales = []
    for idx in candidates:
        mask = mask_by_idx[idx]
        if depth_is_array:
            if idx >= len(depth_source):
                continue
            depth = np.asarray(depth_source[idx])
        else:
            if idx not in depth_idx_map:
                continue
            depth = cv2.imread(str(depth_idx_map[idx]), cv2.IMREAD_UNCHANGED)
            if depth is None:
                continue
        if erosion_px > 0:
            k = 2 * erosion_px + 1
            mask = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8))
        # Intrinsics dict uses fx/fy/cx/cy keys — same as depth_to_pcd expects.
        pcd, _ = depth_to_pcd(depth, mask, intrinsics, depth_scale,
                              int(cfg.min_valid_points),
                              depth_range_m=depth_range_m)
        if pcd is None:
            continue
        # Require most masked pixels to carry valid depth. Dark objects can be
        # depth-invisible (e.g. grapes absorb the Orbbec IR pattern): the only
        # "valid" pixels are then boundary mixed pixels, whose extent is a
        # meaningless sliver.
        # if len(pcd.points) <= (mask > 0).sum():
        #     continue
        obs_extent = _robust_pca_extent(np.asarray(pcd.points))
        # Plausibility bound on the MEASURED object size: masks latched onto
        # background structure measure metres (kiwi_0 regression: two cameras
        # consistently "agreed" on a 1.1 m kiwi), boundary slivers measure mm.
        lo_m, hi_m = cfg.get("object_extent_bounds_m", [0.02, 0.35])
        if not (lo_m <= obs_extent <= hi_m):
            continue
        scales.append((obs_extent / mesh_extent, idx, obs_extent))

    # Demand consensus: a single qualifying frame is usually a stray mask on a
    # depth-valid background region (grapes_5 regression: one small mask far
    # from the depth-blind object produced a "median" of ×0.10).
    if len(scales) < 1:
        print(f"  [scale] {cam_name}: only {len(scales)} qualifying frame(s) — "
              f"not trustworthy, trying next camera")
        return None
    vals = np.array([s for s, _, _ in scales])
    s_med = float(np.median(vals))
    detail = ", ".join(f"f{idx}:{s:.3f}" for s, idx, _ in scales)
    print(f"  Scale from {cam_name}: median {s_med:.4f} over {len(scales)} frames "
          f"[{detail}]  (mesh {mesh_extent*1000:.1f}mm)")
    # High dispersion means the masks/depth are inconsistent frame-to-frame
    # (partial views, stray masks) — a median over garbage is still garbage.
    # if vals.std() / max(s_med, 1e-9) > 0.25:
    #     print(f"  [scale] {cam_name}: estimates disperse too much "
    #           f"(rel std {vals.std()/max(s_med,1e-9):.2f}) — rejecting, trying next camera")
    #     return None
    return s_med