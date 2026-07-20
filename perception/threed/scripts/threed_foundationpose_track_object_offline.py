"""Offline 6D object tracking over extracted recordings using FoundationPose.

Replacement for the ICP-based tracker (threed_icp_track_object_offline.py):
render-and-compare pose estimation with the SAM3D mesh, registered from the
first valid SAM mask and tracked frame-to-frame, with frame-local quality
gating and automatic re-registration (see FoundationPoseEstimator).

Writes the same artifacts as the ICP script so downstream D2T consumers are
unchanged:
  <recording>/<output_subdir>/foundationpose_<camera>.npz
  <recording>/threed_object/threed_object.npy

An existing threed_object.npy (e.g. from the ICP tracker) is backed up once to
threed_object_icp_backup.npy before being overwritten.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm

from perception.threed.foundationpose_pose_estimator import FoundationPoseEstimator
from perception.threed.recording_io import (
    depth_to_pcd,
    discover_recordings,
    find_mesh_path,
    get_cam2robot,
    get_cameras,
    get_color_dir,
    get_depth_dir,
    get_depth_scale,
    get_file_index,
    get_intrinsics,
    load_best_frames,
    load_image_folder,
    load_masks_npy,
    load_recording_metadata,
    resolve_mesh_scale,
    write_threed_object_poses,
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
                              int(cfg.min_valid_points))
        if pcd is None:
            continue
        # Require most masked pixels to carry valid depth. Dark objects can be
        # depth-invisible (e.g. grapes absorb the Orbbec IR pattern): the only
        # "valid" pixels are then boundary mixed pixels, whose extent is a
        # meaningless sliver.
        if len(pcd.points) < 0.5 * (mask > 0).sum():
            continue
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
    if len(scales) < 3:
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
    if vals.std() / max(s_med, 1e-9) > 0.25:
        print(f"  [scale] {cam_name}: estimates disperse too much "
              f"(rel std {vals.std()/max(s_med,1e-9):.2f}) — rejecting, trying next camera")
        return None
    return s_med


def save_debug_overlay(out_dir: Path, frame_idx: int, rgb: np.ndarray,
                       pose: np.ndarray, K: np.ndarray,
                       to_origin: np.ndarray, bbox: np.ndarray) -> None:
    """Save the color image with the projected oriented box + pose axes."""
    from Utils import draw_posed_3d_box, draw_xyz_axis  # FoundationPose utils

    center_pose = pose @ np.linalg.inv(to_origin)
    vis = draw_posed_3d_box(K, img=rgb.copy(), ob_in_cam=center_pose, bbox=bbox)
    vis = draw_xyz_axis(vis, ob_in_cam=center_pose, scale=0.05, K=K,
                        thickness=2, transparency=0, is_input_rgb=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{frame_idx:05d}.png"),
                cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def run_camera_pipeline(
    recording_dir: Path,
    cam_name: str,
    mesh: trimesh.Trimesh,
    meta: dict,
    cfg,
    obj_cfg,
    mesh_path: Path,
    pca_scale: float,
) -> None:
    """Track the object through one camera's stream of one recording."""
    print(f"\n  Camera: {cam_name}")

    out = recording_dir / cfg.output_subdir / cfg.output_pattern.format(camera=cam_name)
    if out.exists():
        if cfg.get("skip_existing", False):
            print(f"    [SKIP] output already exists: {out}")
            return
        print(f"    [WARN] overwriting existing output: {out}")

    intrinsics  = get_intrinsics(cam_name, cfg)
    depth_scale = get_depth_scale(meta, cam_name, cfg)
    cam2robot   = get_cam2robot(meta, cam_name, cfg)
    depth_dir   = get_depth_dir(recording_dir, cam_name, cfg)
    color_dir   = get_color_dir(recording_dir, cam_name, cfg)

    if not depth_dir.is_dir():
        print(f"    [SKIP] depth_dir not found: {depth_dir}")
        return
    if color_dir is None:
        print(f"    [SKIP] color_dir not found (FoundationPose needs RGB)")
        return

    masks_root = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir)
    npy_path   = masks_root / "segmentation_masks.npy"
    if not npy_path.exists():
        print(f"    [SKIP] segmentation_masks.npy not found: {npy_path}")
        return
    mask_by_idx = load_masks_npy(npy_path, cam_name)
    if not mask_by_idx:
        print(f"    [SKIP] no masks for camera '{cam_name}' in {npy_path}")
        return

    depth_source   = load_image_folder(depth_dir)
    depth_is_array = isinstance(depth_source, np.ndarray)
    color_idx_map  = {get_file_index(f): f for f in load_image_folder(color_dir)}

    if depth_is_array:
        frame_ids = [i for i in range(len(depth_source)) if i in color_idx_map]
    else:
        depth_idx_map = {get_file_index(f): f for f in depth_source}
        frame_ids = sorted(set(depth_idx_map) & set(color_idx_map))

    print(f"    depth_dir   : {depth_dir}")
    print(f"    depth_scale : {depth_scale}")
    print(f"    intrinsics  : {intrinsics}")
    print(f"    cam2robot   : {'from metadata' if cam2robot is not None else 'None (camera frame only)'}")
    print(f"    frames      : {len(frame_ids)} with depth+color "
          f"({len(mask_by_idx)} have masks)")
    if not frame_ids:
        print("    [SKIP] No frames with both depth and color.")
        return

    # Depth-blindness check: glossy/translucent objects can specularly reflect
    # or subsurface-scatter the projector/IR pattern (grapes on Orbbec), leaving
    # no valid depth inside the mask. FoundationPose cannot register without
    # object depth — skip such cameras outright.
    # 10 is a cheap number of frames to decide whether to reject a camera
    probe = sorted((i for i in mask_by_idx if i in set(frame_ids)),
                   key=lambda i: (mask_by_idx[i] > 0).sum(), reverse=True)[:10]
    fracs = []
    for i in probe:
        dep = (np.asarray(depth_source[i]) if depth_is_array
               else cv2.imread(str(depth_idx_map[i]), cv2.IMREAD_UNCHANGED))
        if dep is None:
            continue
        m = mask_by_idx[i] > 0
        if m.ndim == 3:
            m = m[..., 0]
        fracs.append(float((dep[m] > 0).sum() / max(m.sum(), 1)))
    if fracs and float(np.median(fracs)) < 0.2: # median of 10 largest masks has less than 20 percent valid depth pixels
        print(f"    [SKIP] object is depth-blind for this camera "
              f"(median valid-depth fraction in mask: {np.median(fracs):.2f})")
        return

    estimator = FoundationPoseEstimator(
        mesh, intrinsics,
        min_mask_px=int(cfg.min_valid_points),
        **OmegaConf.to_container(cfg.foundationpose, resolve=True),
    )

    # Debug-overlay geometry (oriented bbox in mesh frame).
    debug_every = int(cfg.get("save_debug_every_n", 0))
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    debug_dir = recording_dir / "threed_object" / "fp_debug" / cam_name

    T_camera_list, T_robot_list = [], []
    fitness_list, rmse_list, iou_list, mode_list, frame_idx_list = [], [], [], [], []
    n_register, n_track = 0, 0

    for file_idx in tqdm(frame_ids, desc=f"FoundationPose {cam_name}"):
        if depth_is_array:
            depth_raw = np.asarray(depth_source[file_idx])
        else:
            depth_raw = cv2.imread(str(depth_idx_map[file_idx]), cv2.IMREAD_UNCHANGED)
            if depth_raw is None:
                continue
        depth_m = depth_raw.astype(np.float32) * depth_scale

        bgr = cv2.imread(str(color_idx_map[file_idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        result = estimator.update(
            color=rgb, mask=mask_by_idx.get(file_idx), depth=depth_m,
        )
        if not np.isfinite(result.pose_matrix).all():
            continue  # registration not possible yet (no/too-small mask)

        if result.extras["mode_used"] == "register":
            n_register += 1
        else:
            n_track += 1

        T_camera_list.append(result.pose_matrix)
        fitness_list.append(result.extras["fitness"])
        rmse_list.append(result.extras["icp_rmse"])
        iou_list.append(result.extras["mask_iou"])
        mode_list.append(result.extras["mode_used"])
        frame_idx_list.append(file_idx)
        if cam2robot is not None:
            T_robot_list.append(cam2robot @ result.pose_matrix)

        if debug_every and len(frame_idx_list) % debug_every == 1:
            save_debug_overlay(debug_dir, file_idx, rgb, result.pose_matrix,
                               estimator.K, to_origin, bbox)

    if not T_camera_list:
        print("    [SKIP] No valid frames processed.")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "T_camera_from_cad": np.array(T_camera_list),
        "icp_fitness":       np.array(fitness_list),
        "icp_rmse":          np.array(rmse_list),
        "mask_iou":          np.array(iou_list),
        "mode_used":         np.array(mode_list),
        "frame_idx":         np.array(frame_idx_list),
        "mesh_path":         str(mesh_path),
        "pca_scale_matrix":  pca_scale * np.eye(3),
        "mesh_scale_scalar": 1.0,
    }
    if cam2robot is not None:
        save_dict["T_robot_from_cad"] = np.array(T_robot_list)
        save_dict["cam2robot"]        = cam2robot
    np.savez(str(out), **save_dict)

    fitness_arr = np.array(fitness_list)
    print(f"    Saved {len(T_camera_list)} poses → {out}")
    print(f"    registrations: {n_register}  tracked: {n_track}")
    print(f"    Avg fitness: {fitness_arr.mean():.4f}  "
          f"(min {fitness_arr.min():.4f}, max {fitness_arr.max():.4f})  "
          f"avg IoU: {np.mean(iou_list):.4f}")


def run_pipeline(cfg):
    data_root = Path(cfg.data_root)
    overrides = OmegaConf.to_container(
        cfg.get("instance_overrides", OmegaConf.create({})), resolve=True
    )

    for instance_name, rec_dir in discover_recordings(data_root, cfg.objects):
        obj_cfg = OmegaConf.create(overrides.get(instance_name, {}))

        print(f"\n{'='*60}")
        print(f"Instance : {instance_name}")
        print(f"Recording: {rec_dir}")

        meta = load_recording_metadata(rec_dir)
        cameras = get_cameras(meta, cfg)
        print(f"Cameras  : {cameras}")

        mesh_path  = find_mesh_path(rec_dir, cameras, cfg, obj_cfg)
        if mesh_path is None:
            print(f"  [SKIP] no mesh found under {rec_dir / Path(cfg.mesh.subdir).parent}")
            continue
        mesh_scale = resolve_mesh_scale(rec_dir, cfg)

        mesh = trimesh.load(str(mesh_path), force="mesh")
        if mesh_scale != 1.0:
            mesh.apply_scale(mesh_scale)
        print(f"  Mesh: {mesh_path} ({len(mesh.faces)} faces, "
              f"extent {np.round(mesh.extents, 4)} m)")

        # SAM3D meshes are not reliably metric — estimate the isotropic
        # correction from the reference camera's observation (any camera as
        # fallback), then hand FoundationPose the centred, scale-corrected
        # mesh.  Downstream consumers rebuild exactly this mesh from
        # (mesh_scale_scalar, pca_scale_matrix) in the saved extras.
        ref_cam = cfg.get("scale_ref_camera", "orbbec")
        ordered = ([ref_cam] + [c for c in cameras if c != ref_cam]
                   if ref_cam in cameras else list(cameras))
        pca_scale = None
        for cam_name in ordered:
            pca_scale = estimate_mesh_scale(rec_dir, cam_name, mesh, meta, cfg, obj_cfg)
            if pca_scale is not None:
                break
        if pca_scale is None:
            print("  [SKIP] could not estimate mesh scale from any camera")
            continue

        centroid = np.asarray(mesh.vertices).mean(axis=0)
        mesh_fp = mesh.copy()
        mesh_fp.vertices = (np.asarray(mesh.vertices) - centroid) * pca_scale
        print(f"  FP mesh: centred, scaled ×{pca_scale:.4f} → "
              f"extent {np.round(mesh_fp.extents, 4)} m")

        for cam_name in cameras:
            run_camera_pipeline(rec_dir, cam_name, mesh_fp, meta, cfg, obj_cfg,
                                mesh_path, pca_scale)

        # Preserve the ICP result once before the shared writer overwrites it.
        existing = rec_dir / "threed_object" / "threed_object.npy"
        backup   = rec_dir / "threed_object" / "threed_object_icp_backup.npy"
        if existing.exists() and not backup.exists():
            shutil.copy2(existing, backup)
            print(f"  Backed up existing threed_object.npy → {backup.name}")

        write_threed_object_poses(rec_dir, cameras, cfg)

        threed_out_dir = rec_dir / "threed_object"
        if threed_out_dir.exists():
            cfg_snap = threed_out_dir / "foundationpose_config.yaml"
            OmegaConf.save(cfg, str(cfg_snap))
            print(f"  Saved FoundationPose config → {cfg_snap}")

        if not cfg.get("keep_intermediate", True):
            fp_dir = rec_dir / cfg.output_subdir
            for cam_name in cameras:
                npz = fp_dir / cfg.output_pattern.format(camera=cam_name)
                npz.unlink(missing_ok=True)
            try:
                fp_dir.rmdir()
            except OSError:
                pass

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    cfg_path = Path(__file__).parent.parent / "cfg" / "foundationpose_track_recordings.yaml"
    cfg = OmegaConf.load(str(cfg_path))
    print(OmegaConf.to_yaml(cfg))
    run_pipeline(cfg)
