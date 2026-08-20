from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm
from perception.threed.utils import estimate_mesh_scale
from perception.threed.io_utils import (
    depth_to_pcd,
    discover_recordings,
    find_mesh_path,
    get_cam2robot,
    get_cameras,
    get_color_dir,
    get_depth_dir,
    get_depth_range,
    get_depth_scale,
    get_file_index,
    get_intrinsics,
    get_mask_dir,
    get_mesh_path,
    load_best_frames,
    load_image_folder,
    load_masks_npy,
    load_recording_metadata,
    resolve_mesh_scale,
    write_threed_object_poses,
)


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
            scale_matrix: np.ndarray,
            obs_extent: float,
            prev_R_icp: np.ndarray | None = None):
    """Align centred CAD to observation; return (T_camera_from_cad, fitness, rmse).

    scale_matrix (3×3) is applied to cad_pcd_centred before ICP and baked into
    the returned transform:  p_cam = T_camera_from_cad @ [p_cad_original; 1]
    i.e.  T[:3,:3] = R_icp @ scale_matrix.

    Geometric ICP parameters are resolved as fractions of obs_extent when the
    corresponding *_fraction keys are present in cfg_icp.
    """
    vs        = _resolve("voxel_size_fraction",    "voxel_size_m",    cfg_icp, obs_extent)
    max_corr  = _resolve("max_corr_dist_fraction", "max_corr_dist_m", cfg_icp, obs_extent)
    nr        = _resolve("normal_radius_fraction",  "normal_radius_m", cfg_icp, obs_extent)

    if not hasattr(run_icp, "_printed_params"):
        print(f"    [ICP params] voxel={vs*1000:.2f}mm  "
              f"max_corr={max_corr*1000:.2f}mm  normal_r={nr*1000:.2f}mm")
        run_icp._printed_params = True

    pts_scaled = np.asarray(cad_pcd_centred.points) @ scale_matrix.T
    cad_scaled = o3d.geometry.PointCloud()
    cad_scaled.points = o3d.utility.Vector3dVector(pts_scaled)
    if cad_pcd_centred.has_colors():
        cad_scaled.colors = cad_pcd_centred.colors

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
    T_camera_from_cad[:3, :3] = R_icp @ scale_matrix
    T_camera_from_cad[:3, 3] = t_icp + centroid_camera

    return T_camera_from_cad, best_fitness, best_rmse, R_icp, icp_method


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
    shared_scale_matrix: np.ndarray,
    mesh_scale: float = 1.0,
    mesh_path: "Path | None" = None,
) -> np.ndarray | None:
    """Run the full ICP pipeline for one camera in one recording.

    shared_scale_matrix: the recording-wide mesh->metric scale, resolved once by
    the caller via estimate_mesh_scale (reference camera first, any other camera
    as fallback -- same ordered algorithm as the FoundationPose script).
    obs_extent is still computed from this camera's own observations, since it
    also resolves the fractional ICP geometric parameters.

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
    depth_range_m = get_depth_range(cam_name, cfg)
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
        mask_idx_map = {get_file_index(f): f for f in mask_files}
        print(f"    mask_dir    : {mask_dir}")

    print(f"    depth_dir   : {depth_dir}")
    print(f"    color_dir   : {color_dir if color_dir else 'N/A'}")
    print(f"    depth_scale : {depth_scale}")
    print(f"    depth_range : {depth_range_m[0]:.3f}-{depth_range_m[1]:.3f} m")
    print(f"    cam2robot   : resolved")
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
        color_idx_map = {get_file_index(f): f for f in color_files}
        print(f"    {len(color_idx_map)} color frames found.")
    elif use_color:
        print(f"    [WARN] colored_icp requested but color_dir not found — "
              f"colors will be absent (ICP will fall back to point_to_plane).")

    if depth_is_array:
        common_indices = sorted(i for i in range(len(depth_source)) if i in available_masks)
        paired = [(i, i) for i in common_indices]
    else:
        depth_idx_map_files = {get_file_index(f): f for f in depth_source}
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
    method_list: list[str] = []   # per-frame ICP variant actually used
    n_colored, n_fallback = 0, 0
    # scale_matrix: recording-wide, resolved by the caller.
    scale_matrix: np.ndarray = shared_scale_matrix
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
            depth, obs_mask, intrinsics, depth_scale, cfg.min_valid_points, rgb=rgb,
            depth_range_m=depth_range_m,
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

        # Compute obs_extent at the first valid frame at or after _PCA_SCALE_FRAME.
        # It only resolves the fractional ICP geometric parameters — the scale
        # itself comes from the caller.
        if obs_extent is None and file_idx >= _PCA_SCALE_FRAME:
            obs_extent = pca_max_extent(obs_pcd)
            print(f"    obs_extent from file_idx={file_idx}: "
                  f"{obs_extent*1000:.1f}mm  [recording-wide scale from caller]")

        # Wait until obs_extent is ready before running ICP.
        if obs_extent is None:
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
        method_list.append(used_method)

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
        # Tracker provenance, so downstream can ablate ICP vs FoundationPose
        # without inferring it from which optional metrics happen to be present.
        "tracker":                    "icp",
        # Per-frame variant, same key FoundationPose uses for register/track —
        # here colored_icp vs the point_to_point fallback.
        "mode_used":                  np.array(method_list),
        "T_camera_from_cad":          np.array(T_camera_list),
        "centroid_in_camera":         np.array(centroid_list),
        "icp_fitness":                np.array(fitness_list),
        "icp_rmse":                   np.array(rmse_list),
        "frame_idx":                  np.array(frame_idx_list),
        "mesh_path":                  str(mesh_path or get_mesh_path(recording_dir, cfg, obj_cfg)),
        "cad_centroid_in_mesh_frame": cad_centroid,
        "pca_scale_matrix":           scale_matrix,
        "mesh_scale_scalar":          float(mesh_scale),
    }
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
            # [ref_cam] + [c for c in cameras if c != ref_cam]
            [ref_cam]
            # if ref_cam in cameras else cameras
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
        # SAM3D meshes are not reliably metric — estimate the isotropic
        # correction ONCE per recording from the reference camera's observation
        # (any other camera as fallback), then use it for every camera.  Same
        # ordered algorithm as the FoundationPose script: without it, a
        # reference camera that is absent or fails the scale guards leaves each
        # camera deriving its own scale, so one recording ends up with a
        # different pca_scale_matrix per camera.
        scale_mesh = trimesh.load(str(mesh_path), force="mesh")
        if mesh_scale != 1.0:
            scale_mesh.apply_scale(mesh_scale)
        pca_scale = None
        for cam_name in ordered_cameras:
            pca_scale = estimate_mesh_scale(
                rec_dir, cam_name, scale_mesh, meta, cfg, obj_cfg
            )
            if pca_scale is not None:
                break
        if pca_scale is None:
            print("  [SKIP] could not estimate mesh scale from any camera")
            continue
        shared_scale_matrix = pca_scale * np.eye(3)

        for cam_name in ordered_cameras:
            run_camera_pipeline(
                rec_dir, cam_name, cad_pcd, cad_centroid, meta, cfg, obj_cfg,
                shared_scale_matrix=shared_scale_matrix,
                mesh_scale=mesh_scale,
                mesh_path=mesh_path,
            )

        write_threed_object_poses(rec_dir, cameras, cfg)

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
