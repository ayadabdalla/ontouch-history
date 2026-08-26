import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm
from perception.threed.utils import estimate_mesh_scale
from perception.threed import manual_alignment as manual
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


# ---------------------------------------------------------------------------
# Grasp gating + rotation-delta constraint
# ---------------------------------------------------------------------------
# Once the gripper holds the object, the object can only move as the hand moves
# it: at 30 Hz that is a few degrees per frame, never the 90-180 degree jumps a
# symmetric, half-occluded strawberry invites ICP to make. From first contact
# onward we therefore refuse rotations that are further than a budget from the
# previous frame's, and fall back to the best alignment that stays inside it.
# Before contact the object is free (it is being approached, and the scene can
# move), so the constraint is off and tracking is exactly as it was.

def rotation_delta_deg(R_ref: np.ndarray, R: np.ndarray) -> float:
    """Geodesic angle between two rotations, in degrees."""
    rel = np.asarray(R_ref, dtype=np.float64).T @ np.asarray(R, dtype=np.float64)
    rotvec, _ = cv2.Rodrigues(np.ascontiguousarray(rel))
    return float(np.degrees(np.linalg.norm(rotvec)))


def clamp_rotation(R_ref: np.ndarray, R: np.ndarray, max_deg: float) -> np.ndarray:
    """Rotate from R_ref towards R by at most max_deg — the geodesic projection.

    Returns R unchanged when it is already inside the budget, so this is a no-op
    on every frame the constraint accepts.
    """
    R_ref = np.asarray(R_ref, dtype=np.float64)
    rel = R_ref.T @ np.asarray(R, dtype=np.float64)
    rotvec, _ = cv2.Rodrigues(np.ascontiguousarray(rel))
    angle = float(np.linalg.norm(rotvec))
    max_rad = float(np.radians(max_deg))
    if angle <= max_rad or angle < 1e-12:
        return np.asarray(R, dtype=np.float64)
    rel_clamped, _ = cv2.Rodrigues(rotvec * (max_rad / angle))
    return R_ref @ rel_clamped


def rotation_budget(gap_frames: int, max_delta_deg: float, max_gap_frames: int,
                    scale_with_gap: bool = True) -> "float | None":
    """Rotation budget for a frame ``gap_frames`` after the last saved pose.

    None means do not constrain this frame. The tracker drops frames it cannot
    explain, so consecutive *saved* poses can be far apart in time, and the budget
    has to cover the motion in between. Scaling a per-frame rate by the gap does
    that for short gaps. For long ones it stops meaning anything: at 5 deg/frame a
    170-frame gap allows 850 deg, and any ceiling low enough to reject a bad fit is
    also low enough to reject a good one. There is no continuity left to enforce
    across a gap that size, so the frame is tracked unconstrained and the chain
    re-anchors on whatever it produces.
    """
    if gap_frames > max_gap_frames:
        return None
    return max_delta_deg * (gap_frames if scale_with_gap else 1)


def select_alignment(candidates, rot_ref_R=None, rot_max_delta_deg=None):
    """Pick the best candidate alignment under the rotation budget.

    candidates are (fitness, rmse, T_cad_to_obs) tuples. Returns
    (best, admissible) — ``admissible`` False means nothing satisfied the budget
    and the caller must project ``best`` onto it.

    Failed fits are dropped first. `_run_one` reports a `colored_icp` that raised
    as its own init transform with fitness 0, and under the constraint such a
    candidate is *always* admissible — its rotation is the reference, so its delta
    is exactly zero. Left in the pool it would beat every real fit that is merely
    out of budget, and the frame would be saved as a fitness-0 copy of the previous
    rotation while reporting `clamped=False`. Whenever anything actually fitted, a
    failure is not a candidate.
    """
    constrained = rot_ref_R is not None and rot_max_delta_deg is not None
    pool = [c for c in candidates if c[0] > 0.0] or list(candidates)

    admissible = pool
    if constrained:
        admissible = [c for c in pool
                      if rotation_delta_deg(rot_ref_R, c[2][:3, :3]) <= rot_max_delta_deg]

    best = max(admissible or pool, key=lambda c: c[0])
    return best, bool(admissible) or not constrained


def load_grasp_flags(recording_dir: Path, cfg) -> "np.ndarray | None":
    """Per-frame "the object is held between the gels" flags, or None if unconstrained.

    The grasp is read off the DIGIT signal with the same detector `D2TDataset`
    filters on (`touch/dataset/d2t_dataset.py`) and the same on-disk score cache
    the extrinsics calibration uses, so all three agree on which frame the grasp
    starts and whichever runs first pays for the decode.

    ``require: both`` is load-bearing for the same reason it is in the calibration:
    the right gel triggers tens to hundreds of frames early on this rig, so an
    ``either`` rule would freeze the object's rotation while it is still being
    approached.

    Indexing: the returned array is indexed by *recording* frame index, which is
    what ``file_idx`` in the ICP loop is — masks come from `segmentation_masks.npy`
    enumerated per recording frame, and the depth arrays share that numbering with
    the ``digit_{side}_frames`` folders.

    The `touch` import is deliberately deferred: `perception/` sits below `touch/`
    in the dependency order, so importing it at module scope would reverse that for
    everyone who imports `perception`. This script is an application and pays the
    import only when the constraint is switched on.
    """
    rc = cfg.get("rotation_constraint", None)
    if rc is None or not rc.get("enabled", False):
        return None

    from touch.dataset.d2t_dataset import (
        CONTACT_THRESHOLD,
        CONTACT_WINDOW,
        combine_contact_sides,
        digit_contact_scores_cached,
        first_contact_index,
    )

    c = rc.get("contact", {}) or {}
    threshold = float(c.get("threshold", CONTACT_THRESHOLD))
    window    = int(c.get("window", CONTACT_WINDOW))
    bg_frame  = int(c.get("bg_frame", 3))
    min_run   = int(c.get("min_run", 3))
    require   = str(c.get("require", "both"))
    cache_dir = c.get("cache_dir", None)

    flags_per_side = {
        side: digit_contact_scores_cached(
            str(recording_dir), side,
            bg_frame=bg_frame, window=window, cache_dir=cache_dir,
        ) > threshold
        for side in ("left", "right")
    }
    contact = combine_contact_sides(flags_per_side["left"], flags_per_side["right"], require)
    if len(contact) == 0:
        print("    [WARN] rotation_constraint enabled but no DIGIT frames found — "
              "tracking this recording unconstrained.")
        return None

    t_grasp = first_contact_index(contact, min_run)
    if t_grasp is None:
        print(f"    [WARN] rotation_constraint enabled but no contact at threshold "
              f"{threshold:.4g} — tracking this recording unconstrained.")
        return None

    # from_first_contact — the grasp is a latch: once closed the object stays held
    #   for the rest of the recording, and a momentary dip in the contact score is
    #   the detector blinking, not the object being released.
    # per_frame_contact — constrain only frames the detector still calls contact,
    #   for recordings that do put the object back down.
    mode = str(rc.get("active_mode", "from_first_contact"))
    if mode == "from_first_contact":
        flags = np.arange(len(contact)) >= t_grasp
    elif mode == "per_frame_contact":
        flags = np.asarray(contact).copy()
        flags[:t_grasp] = False
    else:
        raise ValueError("rotation_constraint.active_mode must be "
                         f"from_first_contact|per_frame_contact, got {mode!r}")

    print(f"    grasp       : frame {t_grasp} onward — {int(flags.sum())}/{len(flags)} "
          f"frames constrained (mode={mode}, require={require}, threshold={threshold:.4g})")
    return flags


def resolve_manual_reference(recording_dir: Path, cam_name: str, file_idx: int,
                             cad_pcd, obs_pcd, scale_matrix: np.ndarray,
                             mesh_path, cfg_manual) -> "np.ndarray | None":
    """Rotation to anchor the pose chain on at first contact, set by hand.

    Reuses a saved anchor when one matches this camera and mesh, so only the first
    run of a recording is interactive. Otherwise it writes the two clouds, opens
    CloudCompare on them, and waits: either for the window to close, or -- when
    the binary is not installed here, which is the normal case in the container --
    for the aligned file to appear over the shared drive.

    Returns None only when the caller asked for that on a missing alignment;
    otherwise a missing or unusable alignment raises, because tracking on past it
    would produce exactly the arbitrary anchor this exists to replace.
    """
    out_dir = recording_dir / "threed_object" / "manual_ref" / cam_name
    pose_path = out_dir / manual.POSE_NAME
    mesh_str = str(mesh_path)

    if not bool(cfg_manual.get("force", False)):
        saved = manual.load_manual_pose(pose_path, camera=cam_name, mesh_path=mesh_str)
        if saved is not None:
            R, saved_frame = saved
            print(f"    manual ref  : reusing {pose_path} (aligned on frame {saved_frame})")
            return R

    # The CAD the tracker actually aligns, and the observation as it stands after
    # every filter -- anything else and the hand alignment is of a different pair.
    cad_scaled = o3d.geometry.PointCloud()
    cad_scaled.points = o3d.utility.Vector3dVector(
        np.asarray(cad_pcd.points) @ scale_matrix.T
    )
    if cad_pcd.has_colors():
        cad_scaled.colors = cad_pcd.colors
    obs_centred = o3d.geometry.PointCloud(obs_pcd)
    obs_centred.translate(-obs_centred.get_center())

    cad_path, obs_path = manual.write_alignment_pair(out_dir, cad_scaled, obs_centred)
    aligned_path = out_dir / manual.ALIGNED_NAME

    print(f"\n    ==== manual reference alignment: {cam_name} frame {file_idx} ====")
    print(f"    CAD : {cad_path}")
    print(f"    OBS : {obs_path}")
    print(f"    Move the CAD onto the observation -- translate as well as rotate, "
          f"the translation is discarded -- but do not scale it. Save it as "
          f"'{manual.ALIGNED_NAME}' in that folder, then close CloudCompare.")

    binary = str(cfg_manual.get("binary", "CloudCompare"))
    if bool(cfg_manual.get("launch", True)):
        if manual.display_is_remote():
            print(f"    DISPLAY={os.environ.get('DISPLAY', '')} is a forwarded X server — "
                  f"rendering through Mesa/llvmpipe (see manual_alignment.external_tool_env).")
        launch = manual.launch_cloudcompare(
            cad_path, obs_path, binary=binary,
            timeout_s=cfg_manual.get("timeout_s", None),
            force_software_gl=cfg_manual.get("software_gl", None),
        )
        if not launch.found:
            print(f"    [INFO] '{binary}' not on PATH — align the files above on "
                  f"another machine; waiting for them.")
        elif launch.crashed and not aligned_path.exists():
            # Without this the run drops straight into an unbounded wait for a
            # file the viewer never got far enough to write, and looks hung.
            raise RuntimeError(
                f"{binary} exited with code {launch.returncode} after "
                f"{launch.elapsed_s:.1f}s without writing {manual.ALIGNED_NAME}. "
                f"Run it by hand on {cad_path} to see why; if the window opened "
                f"but stayed black, that is the GLX vendor fallback described in "
                f"manual_alignment.external_tool_env — set "
                f"manual_reference.software_gl: true to force it."
            )

    if not aligned_path.exists():
        if not manual.wait_for_aligned(aligned_path,
                                       timeout_s=cfg_manual.get("timeout_s", None)):
            raise TimeoutError(f"timed out waiting for {aligned_path}")

    R = manual.recover_rotation(cad_path, aligned_path)
    if manual.rotation_is_identity(R):
        print("    [WARN] the aligned cloud is not rotated relative to the input — "
              "if you meant to rotate it, the save did not take.")
    print(f"    manual ref  : rotation recovered, "
          f"{rotation_delta_deg(np.eye(3), R):.1f}° from the exported CAD")
    return R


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
            prev_R_icp: np.ndarray | None = None,
            rot_ref_R: np.ndarray | None = None,
            rot_max_delta_deg: float | None = None):
    """Align centred CAD to observation; return (T_camera_from_cad, fitness, rmse).

    scale_matrix (3×3) is applied to cad_pcd_centred before ICP and baked into
    the returned transform:  p_cam = T_camera_from_cad @ [p_cad_original; 1]
    i.e.  T[:3,:3] = R_icp @ scale_matrix.

    Geometric ICP parameters are resolved as fractions of obs_extent when the
    corresponding *_fraction keys are present in cfg_icp.

    rot_ref_R / rot_max_delta_deg (both set, or neither) restrict the result to
    rotations within rot_max_delta_deg of rot_ref_R — the previous frame's
    rotation, while the object is grasped. The restriction is applied when
    *choosing* among the candidate alignments, not by constraining ICP itself, so
    a frame that has an admissible fit keeps the best one instead of the best
    overall. Only when no candidate is admissible is the winner projected onto the
    budget and re-refined from there.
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

    def _evaluate(T_cad_to_obs: np.ndarray):
        """(fitness, rmse) of a transform we built rather than fitted.

        Evaluated in the same direction the ICP runs, so the numbers are on the
        same scale as every other frame's — downstream gates on fitness/rmse, and
        a clamped pose must not look better or worse than it is.
        """
        if swap:
            reg = o3d.pipelines.registration.evaluate_registration(
                obs_down, cad_down, max_corr, np.linalg.inv(T_cad_to_obs)
            )
        else:
            reg = o3d.pipelines.registration.evaluate_registration(
                cad_down, obs_down, max_corr, T_cad_to_obs
            )
        return reg.fitness, reg.inlier_rmse

    # Multi-restart: run FPFH+RANSAC (stochastic) + ICP N times, keep every result
    # as a candidate — the rotation constraint below picks among them, so the
    # restarts double as a search for an alignment that is both good and admissible.
    num_restarts = int(cfg_icp.get("num_restarts", 1))
    candidates: list[tuple[float, float, np.ndarray]] = []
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
        candidates.append(_run_one(T_global_cad_to_obs))

    # Temporal warm-starts: the previous *trusted* frame's rotation, and — while
    # the object is grasped — the rotation the constraint is measured against,
    # which is the previous frame's whether or not it cleared the fitness gate.
    # Seeding from the reference is what usually produces an admissible candidate.
    warm_inits = [R for R in (prev_R_icp, rot_ref_R) if R is not None]
    for i, R_init in enumerate(warm_inits):
        if i and np.allclose(R_init, warm_inits[0]):
            continue
        T_warmstart = np.eye(4)
        T_warmstart[:3, :3] = R_init
        candidates.append(_run_one(T_warmstart))

    constrained = rot_ref_R is not None and rot_max_delta_deg is not None
    (best_fitness, best_rmse, best_T), admissible = select_alignment(
        candidates, rot_ref_R, rot_max_delta_deg
    )
    rot_clamped = False

    if not admissible:
        # Every candidate wants to jump further than the hand could have moved the
        # object. Project the best one back onto the budget and refine from there:
        # ICP seeded inside the budget usually stays inside it and recovers some
        # fitness. If it escapes again, keep the projection itself and score it
        # honestly rather than shipping the jump.
        T_proj = best_T.copy()
        T_proj[:3, :3] = clamp_rotation(rot_ref_R, best_T[:3, :3], rot_max_delta_deg)
        fitness, rmse, T_ref = _run_one(T_proj)
        # fitness 0 is the failure return, whose transform is T_proj itself — take
        # the scored projection below rather than a 0 that only looks like a fit.
        if fitness > 0.0 and rotation_delta_deg(rot_ref_R, T_ref[:3, :3]) <= rot_max_delta_deg:
            best_fitness, best_rmse, best_T = fitness, rmse, T_ref
        else:
            # T_proj keeps the translation of the candidate whose rotation was
            # just overwritten, and that is deliberate: `cad_pcd_centred` is
            # centred, so rotating it about the origin does not move its
            # centroid and the optimal translation is very nearly independent of
            # the rotation. The winning candidate's is therefore the best
            # translation estimate available, and re-fitting one at the clamped
            # rotation measurably degrades it (tested: on a partial view of a
            # featured surface it moved the pose 0.2 -> 1.5 mm off truth while
            # raising fitness 0.554 -> 0.567, i.e. it scored the objective, not
            # the pose).
            best_fitness, best_rmse = _evaluate(T_proj)
            best_T = T_proj
        rot_clamped = True

    rot_info = {
        "budget_deg": float(rot_max_delta_deg) if constrained else float("nan"),
        "clamped": rot_clamped,
    }

    # Build full camera-frame transform.
    # best_T = T_cad_to_obs_centred: p_obs_centred ≈ R @ p_cad_scaled + t
    # So in camera frame: p_cam = R @ scale_matrix @ p_cad + t + centroid_camera
    R_icp = best_T[:3, :3]
    t_icp = best_T[:3, 3]
    T_camera_from_cad = np.eye(4)
    T_camera_from_cad[:3, :3] = R_icp @ scale_matrix
    T_camera_from_cad[:3, 3] = t_icp + centroid_camera

    return T_camera_from_cad, best_fitness, best_rmse, R_icp, icp_method, rot_info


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
    grasped_list: list[bool] = []      # was the rotation constraint active
    rot_delta_list: list[float] = []   # rotation change from the previous frame [deg]
    rot_budget_list: list[float] = []  # budget value applied, NaN when unconstrained
    rot_clamped_list: list[bool] = []  # list of booleans for the above budget, no admissible candidate from the ICP restarts output → projected onto the budget
    n_colored, n_fallback = 0, 0
    # scale_matrix: recording-wide, resolved by the caller.
    scale_matrix: np.ndarray = shared_scale_matrix
    obs_extent:   float | None     = None  # PCA extent of this camera's observation [m]
    best_frames = load_best_frames(recording_dir)
    _PCA_SCALE_FRAME = best_frames[cam_name]["frame_idx"] if cam_name in best_frames else int(OmegaConf.select(cfg, "mesh.pca_scale_frame", default=5))  # first valid frame at or after this file index
    prev_R_icp: np.ndarray | None = None   # rotation from previous frame for warm-start
    warm_start_min_fitness = float(cfg.get("warm_start_min_fitness", 0.3))

    # Rotation-delta constraint, active once the DIGIT gels say the object is held.
    grasp_flags = load_grasp_flags(recording_dir, cfg)
    rot_cfg = cfg.get("rotation_constraint", {}) or {}
    max_delta_deg  = float(rot_cfg.get("max_delta_deg", 5.0))
    max_gap_frames = int(rot_cfg.get("max_gap_frames", 5))
    gap_scaled     = bool(rot_cfg.get("scale_with_frame_gap", True))
    n_gap_skipped  = 0   # grasped frames left unconstrained by the gap rule
    # Reference for the delta: the rotation of the last frame that produced a pose,
    # trusted or not. It has to be the last *saved* pose rather than the last
    # high-fitness one, or the budget would be measured against a rotation several
    # frames old while the hand kept moving — and it is the saved chain, not the
    # trusted one, that must stay continuous.
    last_R: np.ndarray | None = None
    last_frame_idx: int | None = None

    # Hand-aligned anchor at first contact. The constraint keeps the chain
    # continuous; this decides what it is continuous *with*.
    manual_cfg      = cfg.get("manual_reference", {}) or {}
    manual_enabled  = bool(manual_cfg.get("enabled", False))
    manual_frame    = manual_cfg.get("anchor_frame", None)
    manual_refine   = float(manual_cfg.get("refine_deg", 0.0))
    manual_R: np.ndarray | None = None
    manual_resolved = False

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

        # Constrain the rotation only while the object is held, only once there is
        # a previous saved pose to measure against, and only when that pose is
        # recent enough for the comparison to mean something (see rotation_budget).
        rot_ref_R, rot_budget_deg = None, None
        grasped_now = bool(
            grasp_flags is not None
            and file_idx < len(grasp_flags)
            and grasp_flags[file_idx]
        )
        # The anchor frame: first contact by default, or a chosen frame if the
        # object is too occluded there to align by eye.
        at_anchor = manual_enabled and not manual_resolved and (
            file_idx >= int(manual_frame) if manual_frame is not None else grasped_now
        )
        if at_anchor:
            try:
                manual_R = resolve_manual_reference(
                    recording_dir, cam_name, file_idx, cad_pcd, obs_pcd,
                    scale_matrix, mesh_path or get_mesh_path(recording_dir, cfg, obj_cfg),
                    manual_cfg,
                )
            except (ValueError, TimeoutError, RuntimeError) as exc:
                if str(manual_cfg.get("on_missing", "error")) != "skip":
                    raise
                print(f"    [WARN] manual reference unavailable ({exc}); "
                      f"anchoring on ICP instead.")
                manual_R = None
            manual_resolved = True

        if at_anchor and manual_R is not None:
            # Pin this frame to the hand alignment: a zero budget makes every
            # candidate inadmissible, so run_icp projects onto the manual rotation
            # and scores it. refine_deg > 0 lets ICP tidy it up within that much.
            rot_ref_R, rot_budget_deg = manual_R, manual_refine
        elif grasped_now and last_R is not None:
            budget = rotation_budget(
                file_idx - last_frame_idx, max_delta_deg, max_gap_frames, gap_scaled
            )
            if budget is None:
                n_gap_skipped += 1
            else:
                rot_ref_R, rot_budget_deg = last_R, budget

        T_cam, fitness, rmse, R_icp, used_method, rot_info = run_icp(
            cad_pcd, obs_pcd, centroid, cfg.icp,
            scale_matrix=scale_matrix, obs_extent=obs_extent,
            prev_R_icp=prev_R_icp,
            rot_ref_R=rot_ref_R,
            rot_max_delta_deg=rot_budget_deg,
        )
        # Recorded for every frame, grasped or not: the unconstrained deltas are
        # what say whether the budget is generous or is doing the tracking.
        rot_delta_deg = rotation_delta_deg(last_R, R_icp) if last_R is not None else float("nan")
        last_R, last_frame_idx = R_icp, file_idx
        if used_method == "colored_icp":
            n_colored += 1
        else:
            n_fallback += 1
        # Only propagate warm-start if this frame's alignment is trustworthy.
        if fitness >= warm_start_min_fitness:
            prev_R_icp = R_icp

        if at_anchor and manual_R is not None:
            # Written after the fit so the stored anchor carries the fitness it
            # actually achieved -- the number that says whether the alignment was
            # any good. Re-saved on every run, including from a reused anchor.
            used_method = "manual_anchor"
            manual.save_manual_pose(
                recording_dir / "threed_object" / "manual_ref" / cam_name / manual.POSE_NAME,
                manual_R, frame_idx=file_idx, camera=cam_name,
                mesh_path=str(mesh_path or get_mesh_path(recording_dir, cfg, obj_cfg)),
                pca_scale=float(scale_matrix[0, 0]), fitness=fitness, rmse=rmse,
            )
            print(f"    manual ref  : anchored frame {file_idx} at fitness {fitness:.4f}, "
                  f"rmse {rmse*1000:.2f}mm")

        T_camera_list.append(T_cam)
        centroid_list.append(centroid)
        fitness_list.append(fitness)
        rmse_list.append(rmse)
        frame_idx_list.append(file_idx)
        method_list.append(used_method)
        grasped_list.append(grasped_now)
        rot_delta_list.append(rot_delta_deg)
        rot_budget_list.append(float(rot_info["budget_deg"]))
        rot_clamped_list.append(bool(rot_info["clamped"]))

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
        # Rotation-delta constraint trace. `grasped` says the constraint was
        # active, `rot_clamped` says it actually bit (no candidate was admissible),
        # `rot_delta_deg` is the rotation change from the previous saved pose and is
        # recorded on unconstrained frames too, as the baseline for the budget.
        "grasped":                    np.array(grasped_list, dtype=bool),
        "rot_delta_deg":              np.array(rot_delta_list, dtype=float),
        "rot_budget_deg":             np.array(rot_budget_list, dtype=float),
        "rot_clamped":                np.array(rot_clamped_list, dtype=bool),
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

    grasped_arr = np.array(grasped_list, dtype=bool)
    if grasped_arr.any():
        deltas = np.array(rot_delta_list, dtype=float)
        free, grasped = deltas[~grasped_arr], deltas[grasped_arr]
        free, grasped = free[np.isfinite(free)], grasped[np.isfinite(grasped)]
        n_constrained = int(np.sum(np.isfinite(rot_budget_list)))
        print(f"    Rotation constraint: {int(grasped_arr.sum())}/{len(grasped_arr)} frames "
              f"grasped, {n_constrained} constrained, {int(np.sum(rot_clamped_list))} clamped "
              f"({max_delta_deg:.1f}°/frame; {n_gap_skipped} left unconstrained by gaps "
              f"over {max_gap_frames} frames)")
        if len(grasped):
            print(f"    Frame-to-frame rotation: grasped median {np.median(grasped):.1f}° "
                  f"max {grasped.max():.1f}°"
                  + (f" | pre-grasp median {np.median(free):.1f}° max {free.max():.1f}°"
                     if len(free) else ""))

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
        ref_cam = OmegaConf.select(cfg, "mesh.pca_scale_ref_camera", default="orbbec")
        ordered_cameras = ( 
            [ref_cam] #+ [c for c in cameras if c != ref_cam]
            # if ref_cam in cameras else cameras
        ) #TODO: currently using only the reference camera for mesh scale estimation

        # --- mesh (loaded once per recording, shared across cameras) ---
        # Try the ref cam then fall back to each camera in priority order if they are given.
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
        # correction ONCE per recording from the reference camera's observation,
        # then use it for every camera, assuming that the scale obtained is the physically correct one.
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

        for cam_name in ordered_cameras: #TODO: currently using only the reference camera for 6D pose estimation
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
