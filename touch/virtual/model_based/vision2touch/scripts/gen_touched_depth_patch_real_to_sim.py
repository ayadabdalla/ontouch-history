"""
Replays real robot recordings in MuJoCo simulation to generate synthetic RGB-D
images of contact patches as seen by the DIGIT tactile sensor cameras.

Config, data layout, XML requirements, and output format are documented in
../depth_patch/README.md.
"""
import contextlib
import glob as glob_module
import os
import shutil
import tempfile
import time
import logging
import numpy as np
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from touch.virtual.model_based.vision2touch.depth_patch.math_renderer_utils import maybe_deg2rad
from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import ensure_Tx7
from touch.virtual.model_based.vision2touch.depth_patch.gripper_renderer_utils import load_gripper_width_series
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import best_pose_by_rmse, load_offline_tracker_poses
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import recording_root_from_traj
from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


def _make_scaled_mesh_obj(src_mesh_path: str, pca_scale_matrix: np.ndarray,
                          mesh_scale: float, out_path: str) -> str:
    """Write a pre-scaled, centred OBJ that matches what the ICP tracker used.

    Applies ``mesh_scale`` (uniform) then ``pca_scale_matrix`` (3×3) to the
    source mesh vertices — identical to what icp_track_recordings does
    on-the-fly — and writes the result to ``out_path``.
    """
    import open3d as o3d
    mesh_o3d = o3d.io.read_triangle_mesh(src_mesh_path)
    mesh_o3d.scale(mesh_scale, center=[0, 0, 0])
    vertices = np.asarray(mesh_o3d.vertices)
    centroid = vertices.mean(axis=0)
    vertices = (vertices - centroid) @ pca_scale_matrix.T
    mesh_o3d.vertices = o3d.utility.Vector3dVector(vertices)
    mesh_o3d.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, mesh_o3d)
    logging.info("Wrote pre-scaled mesh OBJ: %s  (mesh_scale=%.4g)", out_path, mesh_scale)
    return out_path


# ------------------ config ------------------
CFG_PATH = "config/gen_touched_depth_patch_real_to_sim.yaml"
cfg = OmegaConf.load(CFG_PATH)
# ------------------ main ------------------
def _load_cam_to_robot(path):
    """Load a 4×4 camera-to-robot matrix from a .npy or .npz file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        mat = np.load(path)
    elif ext == ".npz":
        d = np.load(path, allow_pickle=True)
        mat = None
        for key in ("cam_to_robot", "T_cam_to_robot", "T", "matrix", "transform"):
            if key in d:
                mat = d[key]
                break
        if mat is None:
            raise KeyError(f"None of the expected keys found in {path}: {list(d.keys())}")
    else:
        raise ValueError(f"Unsupported cam-to-robot file extension: {ext}")
    mat = np.asarray(mat)
    if mat.shape != (4, 4):
        raise ValueError(f"cam_to_robot must be (4,4), got {mat.shape}")
    return mat


def main():
    # ------------------------------------------------------------------
    # Load camera-to-robot transform once (used for all recordings when
    # the offline tracker did not save T_robot_from_cad).
    # ------------------------------------------------------------------
    cam_to_robot = None
    cam_to_robot_path = cfg.data_data_layout.cam_to_robot
    if cam_to_robot_path and os.path.isfile(str(cam_to_robot_path)):
        try:
            cam_to_robot = _load_cam_to_robot(cam_to_robot_path)
            logging.info("Loaded cam-to-robot transform from: %s", cam_to_robot_path)
        except Exception as e:
            logging.warning("Could not load cam-to-robot matrix from %s: %s", cam_to_robot_path, e)
    elif cam_to_robot_path:
        logging.warning("cam_to_robot set but file not found: %s", cam_to_robot_path)

    # ------------------------------------------------------------------
    # Walk data.root recursively to collect all recording dirs across all
    # object types and object instances.
    # Structure: data.root/<obj_type>/<instance>/<extracted_recording>/
    # data.objects: {obj_type: [instance_names] or null (= all instances)}
    # ------------------------------------------------------------------
    collection_dir = cfg.data.root
    objects_to_process = OmegaConf.to_container(cfg.data.objects, resolve=True)
    extracted_dirs = []  # list of (path, obj_type)
    for obj_type, instances_filter in sorted(objects_to_process.items()):
        obj_type_path = os.path.join(collection_dir, obj_type)
        if not os.path.isdir(obj_type_path):
            logging.warning("Object type dir not found: %s; skipping.", obj_type_path)
            continue
        for instance in sorted(os.listdir(obj_type_path)):
            if instances_filter is not None and instance not in instances_filter:
                continue
            instance_path = os.path.join(obj_type_path, instance)
            if not os.path.isdir(instance_path):
                continue
            for recording in sorted(os.listdir(instance_path)):
                if not recording.startswith(cfg.data.extracted_prefix):
                    continue
                extracted_folder_path = os.path.join(instance_path, recording)
                if not os.path.isdir(extracted_folder_path):
                    continue
                existing_output_dir = os.path.join(extracted_folder_path, cfg.output.dir)
                if not cfg.output.overwrite and os.path.isdir(existing_output_dir) and os.listdir(existing_output_dir):
                    continue
                extracted_dirs.append((extracted_folder_path, obj_type))

    extracted_dirs.sort(key=lambda x: x[0])
    for recording_dir, _ in extracted_dirs:
        traj_path = os.path.join(recording_dir, cfg.data_data_layout.traj)

        # ------------------------------------------------------------------
        # Discover per-recording source mesh.
        # Prefer mesh.obj (the vertex-colored mesh matching the ICP PLY),
        # fall back to any .obj that is not a *_old* variant.
        # ------------------------------------------------------------------
        mesh_dir = os.path.join(recording_dir, cfg.data_data_layout.mesh_dir)
        preferred_obj = os.path.join(mesh_dir, "mesh.obj")
        if os.path.isfile(preferred_obj):
            src_mesh_path = preferred_obj
        else:
            obj_files = [f for f in sorted(glob_module.glob(os.path.join(mesh_dir, "*.obj")))
                         if "_old" not in os.path.basename(f)]
            if not obj_files:
                obj_files = sorted(glob_module.glob(os.path.join(mesh_dir, "*.obj")))
            if not obj_files:
                logging.warning("No .obj mesh found under %s; skipping recording.", mesh_dir)
                continue
            src_mesh_path = obj_files[0]
            if len(obj_files) > 1:
                logging.warning("Multiple .obj files found; using: %s", src_mesh_path)

        # ------------------------------------------------------------------
        # Load pca_scale_matrix and mesh_scale_scalar from the ICP NPZ so the
        # renderer uses the same effective mesh shape as the pose tracker.
        # ------------------------------------------------------------------
        pose_keys = list(cfg.pose.keys)
        pose_tracker_dir = os.path.join(recording_dir, cfg.data_layout.pose_tracker_dir)
        pose_tracker_pattern = cfg.data_layout.pose_tracker_pattern

        pca_scale_matrix = np.eye(3)
        mesh_scale_scalar = 1.0
        for key in pose_keys:
            npz_candidate = os.path.join(pose_tracker_dir, pose_tracker_pattern.format(key=key))
            if os.path.isfile(npz_candidate):
                _d = np.load(npz_candidate, allow_pickle=True)
                if "pca_scale_matrix" in _d:
                    pca_scale_matrix = np.asarray(_d["pca_scale_matrix"])
                if "mesh_scale_scalar" in _d:
                    mesh_scale_scalar = float(_d["mesh_scale_scalar"])
                logging.info(
                    "Loaded pca_scale_matrix (det=%.4f) and mesh_scale=%.4g from %s\npca_scale_matrix:\n%s",
                    np.linalg.det(pca_scale_matrix), mesh_scale_scalar, npz_candidate,
                    np.array2string(pca_scale_matrix, precision=4, suppress_small=True),
                )
                break
        else:
            logging.warning("No ICP NPZ found in %s; using identity scale.", pose_tracker_dir)

        # Write a temp OBJ with the combined scale applied (same transform ICP uses).
        tmp_mesh = tempfile.NamedTemporaryFile(
            mode='wb', dir=mesh_dir, suffix='_scaled.obj', delete=False
        )
        tmp_mesh.close()
        scaled_mesh_path = _make_scaled_mesh_obj(
            src_mesh_path, pca_scale_matrix, mesh_scale_scalar, tmp_mesh.name
        )

        # Initialize reusable depth patch renderer (per recording, as mesh differs)
        depth_renderer = DepthPatchRenderer(
            scene_xml_path=cfg.simulation.xml,
            render_width=cfg.simulation.render_w,
            render_height=cfg.simulation.render_h,
            gripper_min_width_m=cfg.simulation.gripper_min_m,
            gripper_max_width_m=cfg.simulation.gripper_max_m,
            gripper_default_cmd=cfg.simulation.gripper_default,
            object_mesh_path=scaled_mesh_path,
            object_scale_path=None,
            object_body_name=cfg.simulation.object_body,
        )

        # Load arm trajectory
        logging.info("Loading trajectory: %s", traj_path)
        joint_traj = maybe_deg2rad(ensure_Tx7(np.load(traj_path)))
        n_traj_frames = joint_traj.shape[0]

        # Load gripper widths
        widths = load_gripper_width_series(os.path.join(recording_dir, cfg.data_layout.gripper_widths))
        n_gripper_frames = len(widths)

        # Load reconstructor poses — one NPZ file per camera key
        tracker_paths = {
            key: os.path.join(pose_tracker_dir, pose_tracker_pattern.format(key=key))
            for key in pose_keys
        }

        poses_by_key = {}
        n_tracker_frames = 0
        for key in pose_keys:
            kpath = tracker_paths[key]
            logging.info("Loading reconstructor poses [%s]: %s", key, kpath)
            kposes, kn = load_offline_tracker_poses(
                kpath, [key],
                camera_to_world=cam_to_robot,
                rmse_reject_percentile=cfg.pose.rmse_reject_percentile,
            )
            poses_by_key.update(kposes)
            n_tracker_frames = max(n_tracker_frames, kn)

        # Set up output folder
        out_dir = os.path.join(recording_root_from_traj(traj_path), cfg.output.dir)
        if cfg.output.overwrite and os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
            logging.info("Removed existing output dir for clean overwrite: %s", out_dir)
        os.makedirs(out_dir, exist_ok=True)

        # Get camera names from renderer
        cam_names = depth_renderer.get_camera_names()

        # Initialize manifest buffers (for .npz)
        manifest = {
            "frame_idx": [],
            "recording_frame_idx": [],
            "timestamp_s": [],
            "pose_source": [],
            "fitness": [],
            "icp_rmse": [],
            "pose_success": [],
            "rgb_paths": {name: [] for name in cam_names},
            "depth_paths": {name: [] for name in cam_names},
        }

        # load timestamps if available
        timestamps_path = os.path.join(recording_root_from_traj(traj_path), cfg.data_data_layout.timestamps)
        frame_dt = None
        timestamps = None  # ensure defined even if timestamps not found

        if timestamps_path and os.path.isfile(timestamps_path):
            logging.info("Loading timestamps: %s", timestamps_path)
            timestamps = np.load(timestamps_path)
            if len(timestamps) >= 2:
                timestamp_diffs = np.diff(timestamps)
                median_dt = np.median(timestamp_diffs)
                if median_dt > 1e-6:
                    frame_dt = float(median_dt)
                    logging.info("Using timestamps with median Δt = %.6f s (%.3f Hz).", frame_dt, 1.0/frame_dt)
                else:
                    logging.error("Timestamps appear constant; falling back to 30 Hz.")
            else:
                logging.error("Not enough timestamps, size=%d; falling back to 30 Hz.", len(timestamps))
        else:
            logging.error("No timestamps found, file: %s; falling back to 30 Hz.", timestamps_path)

        if frame_dt is None or cfg.output.fallback_fps > -1:
            frame_dt = 1.0 / cfg.output.fallback_fps
            logging.info("Frame Δt fallback: %.6f s (%.3f Hz).", frame_dt, cfg.output.fallback_fps)

        # ----- frame loop -----
        frame_idx = 0
        save_every = int(cfg.output.save_every)
        show_viewer = bool(cfg.output.show_viewer)

        ctx = (launch_passive(depth_renderer.model, depth_renderer.data)
               if show_viewer else contextlib.nullcontext())
        last_log = time.time()

        with ctx as viewer:
            for traj_idx in range(n_traj_frames):
                gripper_idx = traj_idx % n_gripper_frames
                recording_frame_idx = traj_idx % n_tracker_frames if n_tracker_frames > 0 else -1

                # --- Decide pose for this frame ---
                chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = (None, None, None, None, {})
                if n_tracker_frames > 0:
                    chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = best_pose_by_rmse(
                        poses_by_key, pose_keys, recording_frame_idx,
                        min_fitness=float(cfg.pose.min_fitness),
                    )

                # Skip frames with no valid pose — no rendering needed
                if sel_pos is None or sel_quat is None:
                    continue

                pose_source  = chosen_key or ""
                fitness_val  = float(sel_fitness) if (sel_fitness is not None and np.isfinite(sel_fitness)) else np.nan
                pose_success = bool(sel_meta.get("success", False))

                # Get gripper width for this frame
                gripper_width = float(widths[gripper_idx])

                # Use the reusable renderer to render the frame
                render_output = depth_renderer.render_frame(
                    object_pose=(sel_pos, sel_quat),
                    robot_qpos=joint_traj[traj_idx],
                    gripper_width=gripper_width,
                    n_sim_steps=int(cfg.simulation.n_sim_steps),
                )

                # Save images and append manifest entry
                if frame_idx % save_every == 0:
                    cam_rgb_paths = {}
                    cam_depth_paths = {}
                    for cam_name in cam_names:
                        rgb_path   = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}.png")
                        depth_path = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.png")
                        iio.imwrite(rgb_path, render_output.rgb[cam_name])
                        iio.imwrite(depth_path, render_output.depth_mm[cam_name])
                        cam_rgb_paths[cam_name] = rgb_path
                        cam_depth_paths[cam_name] = depth_path

                    # Timestamp: prefer sensor ts if available, else synthetic from frame_dt
                    if timestamps is not None and n_tracker_frames > 0 and 0 <= recording_frame_idx < len(timestamps):
                        timestamp = float(timestamps[recording_frame_idx])
                    else:
                        timestamp = float(traj_idx) * frame_dt

                    manifest["frame_idx"].append(frame_idx)
                    manifest["recording_frame_idx"].append(recording_frame_idx if n_tracker_frames > 0 else -1)
                    manifest["timestamp_s"].append(timestamp)
                    manifest["pose_source"].append(pose_source)
                    manifest["fitness"].append(fitness_val)
                    manifest["icp_rmse"].append(float(sel_meta.get("rmse", float("nan"))))
                    manifest["pose_success"].append(pose_success)
                    for cam_name in cam_names:
                        manifest["rgb_paths"][cam_name].append(cam_rgb_paths.get(cam_name, ""))
                        manifest["depth_paths"][cam_name].append(cam_depth_paths.get(cam_name, ""))

                frame_idx += 1

                if show_viewer:
                    viewer.sync()

                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    rmse_val = sel_meta.get("rmse", float("nan"))
                    logging.info(
                        "frame %d/%d | q=%+.3f | grip=%.1f | pose_from=%s | fitness=%s | rmse=%s | success=%s",
                        frame_idx, n_traj_frames,
                        float(joint_traj[traj_idx, 0]),
                        float(depth_renderer.data.ctrl[depth_renderer.act_id]) if depth_renderer.act_id is not None else float('nan'),
                        pose_source or "None",
                        None if not np.isfinite(fitness_val) else fitness_val,
                        None if not np.isfinite(rmse_val) else rmse_val,
                        pose_success,
                    )
        logging.info("End of trajectory reached.")

        # ---- Write manifest to NPZ ----
        manifest_path = os.path.join(out_dir, "cam_renders_index.npz")

        manifest_arrays = {
            "frame_idx": np.array(manifest["frame_idx"], dtype=np.int32),
            "recording_frame_idx": np.array(manifest["recording_frame_idx"], dtype=np.int32),
            "timestamp_s": np.array(manifest["timestamp_s"], dtype=np.float64),
            "pose_source": np.array(manifest["pose_source"]),
            "fitness": np.array(manifest["fitness"], dtype=np.float32),
            "icp_rmse": np.array(manifest["icp_rmse"], dtype=np.float32),
            "pose_success": np.array(manifest["pose_success"], dtype=bool),
        }
        # Add camera string arrays as object dtype
        for cam_name, paths in manifest["rgb_paths"].items():
            manifest_arrays[f"rgb_{cam_name}"] = np.array(paths, dtype=object)
        for cam_name, paths in manifest["depth_paths"].items():
            manifest_arrays[f"depth_{cam_name}"] = np.array(paths, dtype=object)

        np.savez_compressed(manifest_path, **manifest_arrays)
        logging.info("Saved manifest: %s (frames=%d)", manifest_path, len(manifest["frame_idx"]))

        # Clean up renderer and temp scaled mesh
        depth_renderer.close()
        try:
            os.unlink(tmp_mesh.name)
        except OSError:
            pass

if __name__ == "__main__":
    main()
