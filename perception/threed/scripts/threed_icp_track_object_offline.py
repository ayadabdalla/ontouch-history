import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm

from perception.base import ObjectPoseResult


# ---------------------------------------------------------------------------
# Low-level helpers (unchanged from single-camera version)
# ---------------------------------------------------------------------------

def _natural_sort_key(p: Path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


def _get_file_index(p: Path) -> int:
    """Extract the first integer found in the filename stem."""
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else -1


def load_image_folder(directory, extensions=(".png", ".jpg", ".tiff", ".tif")):
    """Return depth frames from a directory.

    If the directory contains exactly one .npy file, load it as an ndarray of
    shape (N, H, W).  Otherwise return a naturally-sorted list of image Paths.
    """
    d = Path(directory)
    npy_files = [f for f in d.iterdir() if f.suffix.lower() == ".npy"]
    if len(npy_files) == 1:
        return np.load(str(npy_files[0]), mmap_mode='r')
    files = [f for f in d.iterdir() if f.suffix.lower() in extensions]
    return sorted(files, key=_natural_sort_key)


def load_masks_npy(npy_path: Path, cam_name: str) -> "dict[int, np.ndarray]":
    """Load per-frame masks for one camera from a multi-camera segmentation_masks.npy.

    The file is List[Dict[cam_name, np.ndarray]] (one dict per recording frame).
    Returns {frame_idx: mask_array} for frames where cam_name is present.
    """
    data = np.load(str(npy_path), allow_pickle=True)
    return {i: d[cam_name] for i, d in enumerate(data)
            if isinstance(d, dict) and cam_name in d}


def depth_to_pcd(depth: np.ndarray, mask: np.ndarray,
                 intrinsics: dict, depth_scale: float, min_points: int,
                 rgb: np.ndarray | None = None):
    """Back-project masked depth to an Open3D PointCloud in camera frame.

    If rgb (H×W×3 uint8) is provided, attaches per-point colors [0,1].
    Returns (pcd, centroid) or (None, None) if too few valid points.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    valid = (mask > 0) & (depth > 0)

    vs, us = np.where(valid)
    if len(vs) < min_points:
        return None, None

    z = depth[vs, us].astype(np.float64) * depth_scale
    x = (us - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (vs - intrinsics["cy"]) * z / intrinsics["fy"]

    pts = np.stack([x, y, z], axis=1)
    centroid = pts.mean(axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if rgb is not None:
        colors = rgb[vs, us].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd, centroid


def load_mesh_as_pcd(mesh_path: str, num_samples: int, scale: float):
    """Sample points from mesh, scale, and centre at origin.

    For PLY files, uses Open3D to preserve vertex colors.
    Returns (centred_pcd, original_centroid_in_mesh_frame).
    """
    mp = Path(mesh_path)
    if mp.suffix.lower() == ".ply":
        mesh_o3d = o3d.io.read_triangle_mesh(str(mp))
        mesh_o3d.scale(scale, center=[0, 0, 0])
        pcd = mesh_o3d.sample_points_uniformly(num_samples)
        if mesh_o3d.has_vertex_colors():
            print(f"  Mesh has vertex colors ({len(pcd.points)} sampled pts with color)")
    else:
        mesh = trimesh.load(str(mp), force="mesh")
        pts = mesh.sample(num_samples).astype(np.float64) * scale
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)

    centroid = np.asarray(pcd.points).mean(axis=0)
    pcd.translate(-centroid)
    return pcd, centroid


def pca_max_extent(pcd: o3d.geometry.PointCloud) -> float:
    """Return the point spread (max − min projection) along the largest PCA axis."""
    pts = np.asarray(pcd.points)
    centered = pts - pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    projections = centered @ Vt[0]          # project onto 1st principal axis
    return float(projections.max() - projections.min())


def _pca_extents_and_axes(pcd: o3d.geometry.PointCloud):
    """Return (extents, Vt) — extents[i] is spread along row Vt[i], descending."""
    pts = np.asarray(pcd.points)
    centered = pts - pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    extents = np.array([np.ptp(centered @ v) for v in Vt])
    return extents, Vt


def scale_cad_to_observation(
    cad_pcd_centred: o3d.geometry.PointCloud,
    obs_pcd: o3d.geometry.PointCloud,
) -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Scale CAD independently along each PCA axis to match the obs PCA extents.

    The obs extents are sorted descending and matched to the CAD axes in the
    same order (largest CAD axis → largest obs extent), so no axis alignment
    is needed.

    Returns (scaled_pcd, S_world) where S_world is a 3×3 matrix such that
    p_scaled = S_world @ p_original (centred CAD point → scaled centred point).
    """
    obs_extents, _      = _pca_extents_and_axes(obs_pcd)
    cad_extents, cad_Vt = _pca_extents_and_axes(cad_pcd_centred)

    if np.any(cad_extents < 1e-9):
        return o3d.geometry.PointCloud(cad_pcd_centred), np.eye(3)

    # Match sorted obs extents to CAD axes (both descending from SVD).
    per_axis = np.sort(obs_extents)[::-1] / cad_extents

    # Build scaling matrix in world frame: S = Vt.T @ diag(per_axis) @ Vt
    S_world = cad_Vt.T @ np.diag(per_axis) @ cad_Vt

    pts_scaled = np.asarray(cad_pcd_centred.points) @ S_world.T
    scaled = o3d.geometry.PointCloud()
    scaled.points = o3d.utility.Vector3dVector(pts_scaled)
    return scaled, S_world


def visualize_alignment(
    cad_pcd_centred: o3d.geometry.PointCloud,
    obs_pcd_camera: o3d.geometry.PointCloud,
    T_camera_from_cad: np.ndarray,
    frame_idx: int,
    cam_name: str,
    fitness: float,
    rmse: float,
):
    """Open an Open3D window showing the aligned CAD (green) vs observed partial cloud (blue)."""
    aligned_cad = o3d.geometry.PointCloud(cad_pcd_centred)
    aligned_cad.transform(T_camera_from_cad)
    aligned_cad.paint_uniform_color([0.0, 0.8, 0.2])   # green = full CAD

    obs_vis = o3d.geometry.PointCloud(obs_pcd_camera)
    obs_vis.paint_uniform_color([0.2, 0.4, 1.0])        # blue  = observed partial

    origin = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)

    title = (f"Frame {frame_idx} | cam: {cam_name} | "
             f"fitness={fitness:.4f}  rmse={rmse*1000:.2f}mm")
    print(f"    [VIZ] {title}  (close window to continue)")
    o3d.visualization.draw_geometries(
        [aligned_cad, obs_vis, origin],
        window_name=title,
        width=1280,
        height=720,
    )


def _resolve(fraction_key, fixed_key, cfg_icp, obs_extent: float) -> float:
    """Return fraction * obs_extent if fraction key exists, else the fixed value."""
    frac = cfg_icp.get(fraction_key)
    if frac is not None:
        return float(frac) * obs_extent
    return float(getattr(cfg_icp, fixed_key))


def fpfh_global_registration(
    cad_down: o3d.geometry.PointCloud,
    obs_down: o3d.geometry.PointCloud,
    feature_radius: float,
    max_corr: float,
) -> np.ndarray:
    """Global registration via FPFH features + RANSAC; returns 4×4 init transform."""
    fpfh_kd = o3d.geometry.KDTreeSearchParamHybrid(radius=feature_radius, max_nn=100)
    cad_fpfh = o3d.pipelines.registration.compute_fpfh_feature(cad_down, fpfh_kd)
    obs_fpfh = o3d.pipelines.registration.compute_fpfh_feature(obs_down, fpfh_kd)

    # Use a looser distance for global search; mutual_filter=False avoids
    # the "too few correspondences" fallback on smooth surfaces.
    global_corr = max_corr * 2.0
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        cad_down, obs_down,
        cad_fpfh, obs_fpfh,
        mutual_filter=False,
        max_correspondence_distance=global_corr,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(global_corr),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100_000, 0.999),
    )
    return result.transformation


def run_icp(cad_pcd_centred: o3d.geometry.PointCloud,
            obs_pcd_camera: o3d.geometry.PointCloud,
            centroid_camera: np.ndarray,
            cfg_icp,
            scale_matrix: np.ndarray | None = None,
            obs_extent: float | None = None,
            prev_R_icp: np.ndarray | None = None):
    """Align centred CAD to observation; return (T_camera_from_cad, fitness, rmse).

    scale_matrix (3×3) is applied to cad_pcd_centred before ICP and baked into
    the returned transform:  p_cam = T_camera_from_cad @ [p_cad_original; 1]
    i.e.  T[:3,:3] = R_icp @ scale_matrix.

    If obs_extent is given, geometric ICP parameters are resolved as fractions
    of it when the corresponding *_fraction keys are present in cfg_icp.
    """
    if obs_extent is None:
        obs_extent = pca_max_extent(obs_pcd_camera)

    vs        = _resolve("voxel_size_fraction",    "voxel_size_m",    cfg_icp, obs_extent)
    max_corr  = _resolve("max_corr_dist_fraction", "max_corr_dist_m", cfg_icp, obs_extent)
    nr        = _resolve("normal_radius_fraction",  "normal_radius_m", cfg_icp, obs_extent)

    if not hasattr(run_icp, "_printed_params"):
        print(f"    [ICP params] voxel={vs*1000:.2f}mm  "
              f"max_corr={max_corr*1000:.2f}mm  normal_r={nr*1000:.2f}mm")
        run_icp._printed_params = True

    if scale_matrix is not None:
        pts_scaled = np.asarray(cad_pcd_centred.points) @ scale_matrix.T
        cad_scaled = o3d.geometry.PointCloud()
        cad_scaled.points = o3d.utility.Vector3dVector(pts_scaled)
        if cad_pcd_centred.has_colors():
            cad_scaled.colors = cad_pcd_centred.colors
    else:
        cad_scaled = o3d.geometry.PointCloud(cad_pcd_centred)

    obs_centred = o3d.geometry.PointCloud(obs_pcd_camera)
    obs_centred.translate(-obs_centred.get_center())

    kd = o3d.geometry.KDTreeSearchParamHybrid(radius=nr, max_nn=cfg_icp.normal_max_nn)

    cad_down = cad_scaled.voxel_down_sample(vs)
    obs_down = obs_centred.voxel_down_sample(vs)
    cad_down.estimate_normals(search_param=kd)
    obs_down.estimate_normals(search_param=kd)

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=cfg_icp.max_iterations,
        relative_fitness=cfg_icp.relative_fitness,
        relative_rmse=cfg_icp.relative_rmse,
    )
    icp_method = cfg_icp.get("method", "point_to_plane")
    swap = cfg_icp.get("swap_source_target", False)

    if icp_method == "point_to_point":
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    elif icp_method == "colored_icp":
        estimation = o3d.pipelines.registration.TransformationEstimationForColoredICP()
        if not cad_down.has_colors() or not obs_down.has_colors():
            print("    [WARN] colored_icp requested but point clouds lack colors — "
                  "falling back to point_to_point")
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
            icp_method = "point_to_point"
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()

    # swap_source_target=True → run ICP(obs→cad) and invert, so every obs point
    # finds a match on the full CAD surface (partial-to-complete is better conditioned).
    # All results are normalised to T_cad_to_obs_centred so downstream logic is unchanged.
    # Applies to all ICP methods including colored_icp.

    def _run_one(T_cad_to_obs_init: np.ndarray):
        """Run one ICP attempt; return (fitness, rmse, T_cad_to_obs_centred)."""
        if icp_method == "colored_icp":
            if swap:
                T_obs_to_cad = np.linalg.inv(T_cad_to_obs_init)
                try:
                    reg = o3d.pipelines.registration.registration_colored_icp(
                        obs_down, cad_down, max_corr, T_obs_to_cad, estimation, criteria,
                    )
                except RuntimeError:
                    return 0.0, 0.0, T_cad_to_obs_init
                return reg.fitness, reg.inlier_rmse, np.linalg.inv(reg.transformation)
            else:
                try:
                    reg = o3d.pipelines.registration.registration_colored_icp(
                        cad_down, obs_down, max_corr, T_cad_to_obs_init, estimation, criteria,
                    )
                except RuntimeError:
                    return 0.0, 0.0, T_cad_to_obs_init
                return reg.fitness, reg.inlier_rmse, reg.transformation
        elif swap:
            T_obs_to_cad = np.linalg.inv(T_cad_to_obs_init)
            reg = o3d.pipelines.registration.registration_icp(
                obs_down, cad_down, max_corr, T_obs_to_cad, estimation, criteria,
            )
            return reg.fitness, reg.inlier_rmse, np.linalg.inv(reg.transformation)
        else:
            reg = o3d.pipelines.registration.registration_icp(
                cad_down, obs_down, max_corr, T_cad_to_obs_init, estimation, criteria,
            )
            return reg.fitness, reg.inlier_rmse, reg.transformation

    # Multi-restart: run FPFH+RANSAC (stochastic) + ICP N times, keep best fitness.
    num_restarts = int(cfg_icp.get("num_restarts", 1))
    best_fitness, best_rmse, best_T = None, None, None
    for restart_i in range(num_restarts):
        if swap:
            T_global_cad_to_obs = np.linalg.inv(
                fpfh_global_registration(obs_down, cad_down, nr, max_corr)
            )
        else:
            T_global_cad_to_obs = fpfh_global_registration(cad_down, obs_down, nr, max_corr)
        if not hasattr(run_icp, "_printed_global") and restart_i == 0:
            src, tgt = (obs_down, cad_down) if swap else (cad_down, obs_down)
            T_eval = np.linalg.inv(T_global_cad_to_obs) if swap else T_global_cad_to_obs
            gf = o3d.pipelines.registration.evaluate_registration(
                src, tgt, max_corr, T_eval
            ).fitness
            print(f"    [FPFH] fitness before ICP: {gf:.4f}")
            run_icp._printed_global = True
        fitness, rmse, T = _run_one(T_global_cad_to_obs)
        if best_fitness is None or fitness > best_fitness:
            best_fitness, best_rmse, best_T = fitness, rmse, T

    # Temporal warm-start: try previous frame's rotation as an additional init.
    if prev_R_icp is not None:
        T_warmstart = np.eye(4)
        T_warmstart[:3, :3] = prev_R_icp
        fitness, rmse, T = _run_one(T_warmstart)
        if fitness > best_fitness:
            best_fitness, best_rmse, best_T = fitness, rmse, T

    # Build full camera-frame transform.
    # best_T = T_cad_to_obs_centred: p_obs_centred ≈ R @ p_cad_scaled + t
    # So in camera frame: p_cam = R @ scale_matrix @ p_cad + t + centroid_camera
    R_icp = best_T[:3, :3]
    t_icp = best_T[:3, 3]
    T_camera_from_cad = np.eye(4)
    T_camera_from_cad[:3, :3] = R_icp @ (scale_matrix if scale_matrix is not None else np.eye(3))
    T_camera_from_cad[:3, 3] = t_icp + centroid_camera

    return T_camera_from_cad, best_fitness, best_rmse, R_icp, icp_method


# ---------------------------------------------------------------------------
# Per-recording metadata helpers
# ---------------------------------------------------------------------------

def load_recording_metadata(recording_dir: Path) -> dict:
    """Load metadata/metadata.npy; return dict (empty if file missing)."""
    meta_path = recording_dir / "metadata" / "metadata.npy"
    if meta_path.exists():
        return np.load(str(meta_path), allow_pickle=True).item()
    return {}


def load_best_frames(recording_dir: Path) -> dict:
    """Load threed_object/best_frames.json; return dict (empty if file missing)."""
    p = recording_dir / "threed_object" / "best_frames.json"
    if p.exists():
        with open(p) as fh:
            return json.load(fh)
    return {}


def get_cameras(meta: dict, cfg) -> list:
    """Return the list of camera names to process for this recording."""
    if cfg.cameras is not None:
        return list(cfg.cameras)
    cameras = meta.get("cameras_used", [])
    if not cameras:
        raise ValueError(
            "No cameras found in metadata and cfg.cameras is null. "
            "Set cfg.cameras explicitly."
        )
    return list(cameras)


def get_cam2robot(meta: dict, cam_name: str, cfg) -> np.ndarray | None:
    """Return cam→robot 4×4 or None if unavailable."""
    extrinsics = meta.get("camera_to_robot_extrinsics", {})
    if cam_name in extrinsics:
        T = np.array(extrinsics[cam_name])
        assert T.shape == (4, 4), f"cam2robot for {cam_name} must be 4×4"
        print(f"    cam2robot [{cam_name}] from metadata:\n{np.round(T, 6)}")
        return T

    fallback = OmegaConf.to_container(cfg.get("cam2robot_fallback", {}), resolve=True)
    path = fallback.get(cam_name)
    if path is not None:
        T = np.load(path)
        assert T.shape == (4, 4)
        print(f"    [WARN] cam2robot [{cam_name}] from fallback file {path}:\n{np.round(T, 6)}")
        return T

    print(f"    [WARN] No cam2robot found for '{cam_name}'; poses will be in camera frame only.")
    return None


def get_depth_scale(meta: dict, cam_name: str, cfg) -> float:
    """Return depth scale (raw_uint16 × scale = metres).

    Priority: depth_scale_override > metadata > depth_scale_fallback.
    """
    override = OmegaConf.to_container(cfg.get("depth_scale_override", {}), resolve=True)
    if cam_name in override and override[cam_name] is not None:
        return float(override[cam_name])

    depth_scales = meta.get("depth_scale", {})
    if cam_name in depth_scales:
        return float(depth_scales[cam_name])

    fallback = OmegaConf.to_container(cfg.get("depth_scale_fallback", {}), resolve=True)
    if cam_name in fallback and fallback[cam_name] is not None:
        return float(fallback[cam_name])

    raise ValueError(
        f"No depth_scale for camera '{cam_name}' in override, metadata, or fallback config."
    )


def get_intrinsics(cam_name: str, cfg) -> dict:
    """Return {fx, fy, cx, cy} from camera_presets."""
    presets = OmegaConf.to_container(cfg.camera_presets, resolve=True)
    preset = presets.get(cam_name, {})
    for k in ("fx", "fy", "cx", "cy"):
        if k not in preset:
            raise ValueError(
                f"Intrinsic '{k}' not found for camera '{cam_name}'. "
                f"Add it to camera_presets in the config."
            )
    return {k: float(preset[k]) for k in ("fx", "fy", "cx", "cy")}


def get_depth_dir(recording_dir: Path, cam_name: str, cfg) -> Path:
    """Return depth data directory for a camera."""
    prefix_map = OmegaConf.to_container(cfg.camera_dir_prefix, resolve=True)
    prefix = prefix_map.get(cam_name, cam_name)
    return recording_dir / f"{prefix}_depth_data"


def get_color_dir(recording_dir: Path, cam_name: str, cfg) -> Path | None:
    """Return color image directory for a camera, or None if it doesn't exist."""
    prefix_map = OmegaConf.to_container(cfg.camera_dir_prefix, resolve=True)
    prefix = prefix_map.get(cam_name, cam_name)
    suffix = cfg.get("color_dir_suffix", "color_images")
    color_dir = recording_dir / f"{prefix}_{suffix}"
    return color_dir if color_dir.is_dir() else None


def get_mask_dir(recording_dir: Path, cam_name: str, cfg, obj_cfg) -> Path:
    """Return mask directory for a camera.

    Tries per-camera sub-directory first; falls back to the root masks dir
    (older recordings with flat mask structure).
    """
    masks_root = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir)
    per_cam = masks_root / cam_name
    if per_cam.is_dir():
        return per_cam
    return masks_root


def get_mesh_path(recording_dir: Path, cfg, obj_cfg) -> Path:
    """Return path to the mesh .obj file."""
    subdir = obj_cfg.get("mesh_subdir", cfg.mesh.subdir)
    return recording_dir / subdir / cfg.mesh.filename


def find_mesh_path(recording_dir: Path, cameras: list, cfg, obj_cfg) -> "Path | None":
    """Return mesh path, trying the configured subdir first then each camera in order."""
    p = get_mesh_path(recording_dir, cfg, obj_cfg)
    if p.exists():
        return p
    base = recording_dir / Path(cfg.mesh.subdir).parent
    for cam in cameras:
        candidate = base / cam / cfg.mesh.filename
        if candidate.exists():
            print(f"  [mesh] primary mesh not found; using {cam}: {candidate}")
            return candidate
    return None


def resolve_mesh_scale(recording_dir: Path, cfg) -> float:
    """Return mesh scale (metres/unit), loading from file if configured."""
    scale = float(cfg.mesh.scale)
    if cfg.mesh.scale_path is not None:
        sp = recording_dir / cfg.mesh.scale_path
        if sp.suffix.lower() == ".npy":
            scale = float(np.load(str(sp)))
        elif sp.suffix.lower() == ".npz":
            scale = float(np.load(str(sp), allow_pickle=True)["scale"])
        elif sp.suffix.lower() == ".json":
            with open(sp) as fh:
                scale = float(json.load(fh)["scale"])
        else:
            raise ValueError(f"Unsupported scale file format: {sp.suffix}")
        print(f"  Loaded mesh scale from {sp}: {scale}")
    return scale


# ---------------------------------------------------------------------------
# Single-camera ICP pipeline
# ---------------------------------------------------------------------------

def run_camera_pipeline(
    recording_dir: Path,
    cam_name: str,
    cad_pcd: o3d.geometry.PointCloud,
    cad_centroid: np.ndarray,
    meta: dict,
    cfg,
    obj_cfg,
    shared_scale_matrix: np.ndarray | None = None,
    mesh_scale: float = 1.0,
    mesh_path: "Path | None" = None,
) -> np.ndarray | None:
    """Run the full ICP pipeline for one camera in one recording.

    shared_scale_matrix: if provided (from the reference camera), skip the local
    PCA scale estimation and use this matrix instead.  obs_extent is still
    computed from this camera's own observations.

    Returns the pca_scale_matrix used (or None on early exit).
    """
    print(f"\n  Camera: {cam_name}")

    # --- check for existing output ---
    out = recording_dir / cfg.output_subdir / cfg.output_pattern.format(camera=cam_name)
    if out.exists():
        if cfg.get("skip_existing", True):
            print(f"    [SKIP] output already exists: {out}")
            saved = np.load(str(out))
            return saved["pca_scale_matrix"] if "pca_scale_matrix" in saved else None
        else:
            print(f"    [WARN] overwriting existing output: {out}")

    intrinsics  = get_intrinsics(cam_name, cfg)
    depth_scale = get_depth_scale(meta, cam_name, cfg)
    cam2robot   = get_cam2robot(meta, cam_name, cfg)
    depth_dir   = get_depth_dir(recording_dir, cam_name, cfg)
    use_color   = cfg.icp.get("method", "point_to_plane") == "colored_icp"
    color_dir   = get_color_dir(recording_dir, cam_name, cfg) if use_color else None

    # --- mask source: multi-camera NPY dict or per-camera image directory ---
    masks_root = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir)
    npy_path   = masks_root / "segmentation_masks.npy"
    mask_npy: "dict[int, np.ndarray] | None" = None
    mask_idx_map: "dict[int, Path]" = {}

    if npy_path.exists():
        mask_npy = load_masks_npy(npy_path, cam_name)
        print(f"    mask_source : {npy_path} ({len(mask_npy)} frames for '{cam_name}')")
        if not mask_npy:
            print(f"    [SKIP] no masks for camera '{cam_name}' in {npy_path}")
            return None
    else:
        mask_dir = get_mask_dir(recording_dir, cam_name, cfg, obj_cfg)
        if not mask_dir.is_dir():
            print(f"    [SKIP] mask_dir not found: {mask_dir}")
            return None
        mask_files   = load_image_folder(mask_dir)
        mask_idx_map = {_get_file_index(f): f for f in mask_files}
        print(f"    mask_dir    : {mask_dir}")

    print(f"    depth_dir   : {depth_dir}")
    print(f"    color_dir   : {color_dir if color_dir else 'N/A'}")
    print(f"    depth_scale : {depth_scale}")
    print(f"    cam2robot   : {'from metadata' if cam2robot is not None else 'None (camera frame only)'}")
    print(f"    intrinsics  : {intrinsics}")

    if not depth_dir.is_dir():
        print(f"    [SKIP] depth_dir not found: {depth_dir}")
        return None

    # --- file lists ---
    depth_source   = load_image_folder(depth_dir)
    depth_is_array = isinstance(depth_source, np.ndarray)
    available_masks = set(mask_npy.keys()) if mask_npy is not None else set(mask_idx_map.keys())

    # Color index map — only populated when colored_icp is requested and dir exists.
    color_idx_map: dict[int, Path] = {}
    if color_dir is not None:
        color_files = load_image_folder(color_dir)
        color_idx_map = {_get_file_index(f): f for f in color_files}
        print(f"    {len(color_idx_map)} color frames found.")
    elif use_color:
        print(f"    [WARN] colored_icp requested but color_dir not found — "
              f"colors will be absent (ICP will fall back to point_to_plane).")

    if depth_is_array:
        common_indices = sorted(i for i in range(len(depth_source)) if i in available_masks)
        paired = [(i, i) for i in common_indices]
    else:
        depth_idx_map_files = {_get_file_index(f): f for f in depth_source}
        common_indices = sorted(set(depth_idx_map_files) & available_masks)
        paired = [(depth_idx_map_files[i], i) for i in common_indices]
        n_d = len(depth_source) - len(paired)
        n_m = len(available_masks) - len(paired)
        if n_d:
            print(f"    Dropped {n_d} depth file(s) with no matching mask.")
        if n_m:
            print(f"    Dropped {n_m} mask frame(s) with no matching depth.")

    print(f"    Matched {len(paired)} depth/mask pairs.")
    if not paired:
        print("    [SKIP] No matched pairs.")
        return None

    # --- ICP loop ---
    T_camera_list, T_robot_list = [], []
    centroid_list, fitness_list, rmse_list, frame_idx_list = [], [], [], []
    n_colored, n_fallback = 0, 0
    # scale_matrix: pre-set from ref camera or computed locally at pca_scale_frame.
    scale_matrix: np.ndarray | None = shared_scale_matrix
    obs_extent:   float | None     = None  # PCA extent of this camera's observation [m]
    best_frames = load_best_frames(recording_dir)
    _PCA_SCALE_FRAME = best_frames[cam_name]["frame_idx"] if cam_name in best_frames else int(cfg.get("pca_scale_frame", 5))  # first valid frame at or after this file index
    prev_R_icp: np.ndarray | None = None   # rotation from previous frame for warm-start
    warm_start_min_fitness = float(cfg.get("warm_start_min_fitness", 0.3))

    for depth_ref, file_idx in tqdm(paired, total=len(paired),
                                    desc=f"ICP {cam_name}"):
        if depth_is_array:
            depth = depth_source[depth_ref]
        else:
            depth = cv2.imread(str(depth_ref), cv2.IMREAD_UNCHANGED)
            if depth is None:
                print(f"    [WARN] Cannot read depth: {depth_ref}")
                continue

        if mask_npy is not None:
            mask = mask_npy.get(file_idx)
        else:
            mf = mask_idx_map[file_idx]
            mask = cv2.imread(str(mf), cv2.IMREAD_UNCHANGED)
        if mask is None:
            print(f"    [WARN] Cannot read mask for frame {file_idx}")
            continue

        # Mask erosion: shrink the segmentation mask before unprojection to
        # eliminate mixed/flying pixels at object edges (depth is a blend of
        # foreground + background at boundaries → appears as 3-D tails).
        erosion_px = int(cfg.get("mask_erosion_px", 0))
        if erosion_px > 0:
            k = 2 * erosion_px + 1
            obs_mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
        else:
            obs_mask = mask

        rgb = None
        if color_idx_map:
            cf = color_idx_map.get(file_idx)
            if cf is not None:
                bgr = cv2.imread(str(cf), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        obs_pcd, centroid = depth_to_pcd(
            depth, obs_mask, intrinsics, depth_scale, cfg.min_valid_points, rgb=rgb
        )
        if obs_pcd is None:
            continue

        # Statistical outlier removal (uniform density pass).
        sor_nn    = cfg.get("outlier_nb_neighbors", 0)
        sor_ratio = cfg.get("outlier_std_ratio", 2.0)
        if sor_nn and sor_nn > 0:
            obs_pcd, _ = obs_pcd.remove_statistical_outlier(
                nb_neighbors=int(sor_nn), std_ratio=float(sor_ratio)
            )
            if len(obs_pcd.points) < cfg.min_valid_points:
                continue
            centroid = np.asarray(obs_pcd.points).mean(axis=0)

        # Radius outlier removal (removes sparse tail clusters).
        ror_pts    = cfg.get("outlier_radius_nb_points", 0)
        ror_radius = cfg.get("outlier_radius_m", 0.01)
        if ror_pts and ror_pts > 0:
            obs_pcd, _ = obs_pcd.remove_radius_outlier(
                nb_points=int(ror_pts), radius=float(ror_radius)
            )
            if len(obs_pcd.points) < cfg.min_valid_points:
                continue
            centroid = np.asarray(obs_pcd.points).mean(axis=0)

        # Keep only the largest DBSCAN cluster (removes isolated dense clusters).
        dbscan_eps = cfg.get("dbscan_eps_m", 0.0)
        dbscan_min = cfg.get("dbscan_min_points", 10)
        if dbscan_eps and dbscan_eps > 0:
            labels = np.array(obs_pcd.cluster_dbscan(
                eps=float(dbscan_eps), min_points=int(dbscan_min), print_progress=False
            ))
            if labels.max() >= 0:  # at least one cluster found
                largest = np.bincount(labels[labels >= 0]).argmax()
                obs_pcd = obs_pcd.select_by_index(np.where(labels == largest)[0])
                if len(obs_pcd.points) < cfg.min_valid_points:
                    continue
                centroid = np.asarray(obs_pcd.points).mean(axis=0)

        # Compute obs_extent at the first valid frame at or after _PCA_SCALE_FRAME;
        # also compute scale locally if not shared from the reference camera.
        if obs_extent is None and file_idx >= _PCA_SCALE_FRAME:
            obs_extent = pca_max_extent(obs_pcd)
            if scale_matrix is None:
                cad_extent = pca_max_extent(cad_pcd)
                s = obs_extent / cad_extent
                scale_matrix = s * np.eye(3)
                print(f"    Isotropic scale from file_idx={file_idx}: {s:.4f}  "
                      f"(obs={obs_extent*1000:.1f}mm  cad={cad_extent*1000:.1f}mm)")
            else:
                print(f"    obs_extent from file_idx={file_idx}  [scale shared from ref camera]")

        # Wait until both scale_matrix and obs_extent are ready before running ICP.
        if scale_matrix is None or obs_extent is None:
            continue

        # Skip ICP for frames before the configured start frame.
        if file_idx < cfg.get("visualize_start_frame", 0):
            continue

        T_cam, fitness, rmse, R_icp, used_method = run_icp(
            cad_pcd, obs_pcd, centroid, cfg.icp,
            scale_matrix=scale_matrix, obs_extent=obs_extent,
            prev_R_icp=prev_R_icp,
        )
        if used_method == "colored_icp":
            n_colored += 1
        else:
            n_fallback += 1
        # Only propagate warm-start if this frame's alignment is trustworthy.
        if fitness >= warm_start_min_fitness:
            prev_R_icp = R_icp

        T_camera_list.append(T_cam)
        centroid_list.append(centroid)
        fitness_list.append(fitness)
        rmse_list.append(rmse)
        frame_idx_list.append(file_idx)

        if cam2robot is not None:
            T_robot_list.append(cam2robot @ T_cam)

        viz_every = cfg.get("visualize_every_n", 0)
        viz_start = cfg.get("visualize_start_frame", 0)
        if viz_every and file_idx >= viz_start and len(T_camera_list) % viz_every == 1:
            visualize_alignment(
                cad_pcd, obs_pcd, T_cam, file_idx, cam_name, fitness, rmse
            )

    if not T_camera_list:
        print("    [SKIP] No valid frames processed.")
        return None

    # --- save ---
    out_dir = recording_dir / cfg.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / cfg.output_pattern.format(camera=cam_name)

    save_dict = {
        "T_camera_from_cad":          np.array(T_camera_list),
        "centroid_in_camera":         np.array(centroid_list),
        "icp_fitness":                np.array(fitness_list),
        "icp_rmse":                   np.array(rmse_list),
        "frame_idx":                  np.array(frame_idx_list),
        "mesh_path":                  str(mesh_path or get_mesh_path(recording_dir, cfg, obj_cfg)),
        "cad_centroid_in_mesh_frame": cad_centroid,
        "pca_scale_matrix":           scale_matrix if scale_matrix is not None else np.eye(3),
        "mesh_scale_scalar":          float(mesh_scale),
    }
    if cam2robot is not None:
        save_dict["T_robot_from_cad"] = np.array(T_robot_list)
        save_dict["cam2robot"]        = cam2robot

    np.savez(str(out), **save_dict)

    fitness_arr = np.array(fitness_list)
    print(f"    Saved {len(T_camera_list)} poses → {out}")
    print(f"    Avg ICP fitness: {fitness_arr.mean():.4f}  "
          f"(min {fitness_arr.min():.4f}, max {fitness_arr.max():.4f})")
    if use_color:
        print(f"    ICP method breakdown: {n_colored} colored_icp, "
              f"{n_fallback} fell back to point_to_point (missing colors)")

    return scale_matrix


# ---------------------------------------------------------------------------
# threed_object_poses writer — same contract as the online controller
# ---------------------------------------------------------------------------

def _write_threed_object_poses(rec_dir: Path, cameras: List[str], cfg) -> None:
    """Reconstruct threed_object from per-camera ICP NPZs and write it to
    threed_object/threed_object.npy in the same format the online
    controller uses: List[Dict[cam_name, ObjectPoseResult]], length = total recording frames.

    Frames for which no valid ICP pose exists for a camera are omitted from that
    camera's dict (same as the online controller when tracking is not available).
    """
    # Determine total recording frame count from any available image folder.
    total_frames: Optional[int] = None
    for folder_name in ("digit_right_frames", "digit_left_frames"):
        folder = rec_dir / folder_name
        if folder.is_dir():
            total_frames = len(list(folder.glob("*.png")))
            break

    if not total_frames:
        print("  [SKIP] threed_object: could not determine total frame count")
        return

    # Load per-camera ICP results.
    cam_results: Dict[str, tuple] = {}
    for cam_name in cameras:
        out_path = rec_dir / cfg.output_subdir / cfg.output_pattern.format(camera=cam_name)
        if not out_path.exists():
            continue
        data = np.load(str(out_path), allow_pickle=True)
        frame_idx   = data["frame_idx"]
        poses       = data["T_camera_from_cad"]
        fitness     = data["icp_fitness"]
        rmse        = data["icp_rmse"]
        T_robot     = data["T_robot_from_cad"] if "T_robot_from_cad" in data else None
        pca_scale   = data["pca_scale_matrix"] if "pca_scale_matrix" in data else np.eye(3)
        mesh_scale  = float(data["mesh_scale_scalar"]) if "mesh_scale_scalar" in data else 1.0
        results = [
            ObjectPoseResult(
                pose_matrix=poses[i],
                mesh=None,
                extras={
                    "fitness":           float(fitness[i]),
                    "icp_rmse":          float(rmse[i]),
                    "pca_scale_matrix":  pca_scale,
                    "mesh_scale_scalar": mesh_scale,
                    **( {"T_robot_from_cad": T_robot[i]} if T_robot is not None else {} ),
                },
            )
            for i in range(len(frame_idx))
        ]
        cam_results[cam_name] = (frame_idx, results)

    if not cam_results:
        print("  [SKIP] threed_object: no per-camera NPZ outputs found")
        return

    # Build List[Dict[cam_name, ObjectPoseResult]], one dict per recording frame.
    poses_by_frame: List[Dict[str, ObjectPoseResult]] = [{} for _ in range(total_frames)]
    for cam_name, (frame_idx_arr, results) in cam_results.items():
        for i, f in enumerate(frame_idx_arr):
            if 0 <= f < total_frames:
                poses_by_frame[f][cam_name] = results[i]

    out_dir = rec_dir / "threed_object"
    out_dir.mkdir(exist_ok=True)
    np.save(str(out_dir / "threed_object.npy"), np.array(poses_by_frame, dtype=object))
    print(f"  Saved threed_object ({total_frames} frames) → {out_dir / 'threed_object.npy'}")


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def discover_recordings(data_root: Path, objects_cfg):
    """Yield (instance_name, recording_dir) for every extracted recording found.

    For each category directory the function scans instance subdirectories
    (those that contain at least one extracted_recording_* folder) and yields
    all extracted recording paths within them.

    objects_cfg: list of category names or dicts, or None to scan all subdirs.
      - "orange"              → all instances under orange/
      - {"orange": ["orange_1"]}  → only orange_1 under orange/
      - null                  → all category directories in data_root
    """
    if objects_cfg is None:
        cats_with_filter = [(d.name, None) for d in sorted(data_root.iterdir()) if d.is_dir()]
    else:
        cats_with_filter = []
        for item in objects_cfg:
            if isinstance(item, str):
                cats_with_filter.append((item, None))
            else:
                # dict or OmegaConf DictConfig: {category: [instance, ...]}
                for cat, instances in item.items():
                    instance_filter = set(instances) if instances else None
                    cats_with_filter.append((cat, instance_filter))

    for cat, instance_filter in cats_with_filter:
        cat_dir = data_root / cat
        if not cat_dir.is_dir():
            print(f"[WARN] Category directory not found: {cat_dir}")
            continue

        for instance_dir in sorted(cat_dir.iterdir()):
            if not instance_dir.is_dir():
                continue
            if instance_filter is not None and instance_dir.name not in instance_filter:
                continue
            rec_dirs = sorted(
                d for d in instance_dir.iterdir()
                if d.is_dir() and d.name.startswith("extracted_recording")
            )
            for rec_dir in rec_dirs:
                yield instance_dir.name, rec_dir


# ---------------------------------------------------------------------------
# Main pipeline — loops objects × cameras
# ---------------------------------------------------------------------------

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

        # --- metadata ---
        meta = load_recording_metadata(rec_dir)
        cameras = get_cameras(meta, cfg)
        print(f"Cameras  : {cameras}")

        # Determine processing order so the reference camera runs first.
        ref_cam = cfg.get("pca_scale_ref_camera", "orbbec")
        ordered_cameras = (
            [ref_cam] + [c for c in cameras if c != ref_cam]
            if ref_cam in cameras else cameras
        )

        # --- mesh (loaded once per recording, shared across cameras) ---
        # Try the configured subdir (orbbec by default) then fall back to
        # each camera in priority order.
        mesh_path  = find_mesh_path(rec_dir, ordered_cameras, cfg, obj_cfg)
        mesh_scale = resolve_mesh_scale(rec_dir, cfg)

        if mesh_path is None:
            print(f"  [SKIP] no mesh found for any camera under {rec_dir / Path(cfg.mesh.subdir).parent}")
            continue

        print(f"  Loading mesh: {mesh_path}")
        cad_pcd, cad_centroid = load_mesh_as_pcd(
            mesh_path, cfg.mesh.samples, mesh_scale
        )
        print(f"  {len(cad_pcd.points)} sample points, "
              f"centroid (before centering): {np.round(cad_centroid, 4)}")
        shared_scale_matrix: np.ndarray | None = None
        for cam_name in ordered_cameras:
            scale = run_camera_pipeline(
                rec_dir, cam_name, cad_pcd, cad_centroid, meta, cfg, obj_cfg,
                shared_scale_matrix=None if cam_name == ref_cam else shared_scale_matrix,
                mesh_scale=mesh_scale,
                mesh_path=mesh_path,
            )
            if cam_name == ref_cam and scale is not None:
                shared_scale_matrix = scale

        _write_threed_object_poses(rec_dir, cameras, cfg)

        # Save a config snapshot so hyperparameters are traceable.
        threed_out_dir = rec_dir / "threed_object"
        if threed_out_dir.exists():
            cfg_snap = threed_out_dir / "icp_config.yaml"
            OmegaConf.save(cfg, str(cfg_snap))
            print(f"  Saved ICP config → {cfg_snap}")

        # Remove intermediate per-camera NPZ files.
        icp_dir = rec_dir / cfg.output_subdir
        for cam_name in cameras:
            npz = icp_dir / cfg.output_pattern.format(camera=cam_name)
            if npz.exists():
                npz.unlink()
                print(f"  Deleted intermediate: {npz.name}")
        try:
            icp_dir.rmdir()
        except OSError:
            pass

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    cfg_path = Path(__file__).parent.parent / "cfg" / "icp_track_recordings.yaml"
    cfg = OmegaConf.load(str(cfg_path))
    print(OmegaConf.to_yaml(cfg))
    run_pipeline(cfg)
