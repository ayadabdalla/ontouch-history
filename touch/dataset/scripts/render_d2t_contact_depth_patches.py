"""
Replays real robot recordings in MuJoCo simulation to generate synthetic RGB-D
images of contact patches as seen by the DIGIT tactile sensor cameras.

Config, data layout, XML requirements, and output format are documented in
../depth_patch/README.md.
"""
import contextlib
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
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import DEFAULT_DEPTH_INLIER_THRESH_M, DEFAULT_MIN_MASK_IOU, SCORE_TRUNCATED, best_pose_by_rmse, first_pose_scale, load_threed_object_poses, reject_high_rmse_poses
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import load_cam_to_robot, load_depth_inlier_thresh, load_extrinsics_override, recording_root_from_traj
from touch.virtual.model_based.vision2touch.depth_patch.object_renderer_utils import find_source_mesh, make_scaled_mesh_obj
from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


# ------------------ config ------------------
cfg_dir = os.path.dirname(os.path.abspath(__file__))
cfg_path = os.environ.get(
    "RENDER_D2T_CFG",
    os.path.join(cfg_dir, "../cfg/render_d2t_contact_depth_patches.yaml"),
)
cfg = OmegaConf.load(cfg_path)
# ------------------ main ------------------
def main():
    # ------------------------------------------------------------------
    # Load camera-to-robot/world transform once (used for all recordings when
    # the offline tracker did not save T_robot/world_from_cad).
    # ------------------------------------------------------------------
    cam_to_robot = None
    cam_to_robot_path = cfg.data_layout.cam_to_robot
    if cam_to_robot_path and os.path.isfile(str(cam_to_robot_path)):
        try:
            cam_to_robot = load_cam_to_robot(cam_to_robot_path)
            logging.info("Loaded cam-to-robot transform from: %s", cam_to_robot_path)
        except Exception as e:
            logging.warning("Could not load cam-to-robot matrix from %s: %s", cam_to_robot_path, e)
    elif cam_to_robot_path:
        logging.warning("cam_to_robot set but file not found: %s", cam_to_robot_path)
    else:
        logging.info("No cam_to_robot path set; will use provided poses as is in world frame, if no T_robot_from_cad is found in threed_object.npy.")

    # Corrected hand-eye calibration, substituted for the one baked into the
    # tracked poses. Empty = render against whatever the tracker used.
    extrinsics_override = load_extrinsics_override(cfg.pose.get("extrinsics_override", None))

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
        traj_path = os.path.join(recording_dir, cfg.data_layout.traj)

        # ------------------------------------------------------------------
        # Locate threed_object dir and find the source mesh (first key with
        # a mesh.ply).
        # ------------------------------------------------------------------
        pose_keys = list(cfg.pose["keys"])
        threed_object_dir = os.path.join(recording_dir, cfg.data_layout.threed_object_dir)

        src_mesh_path = find_source_mesh(threed_object_dir, pose_keys)
        if src_mesh_path is None:
            logging.warning("No mesh.ply found under %s; skipping recording.", threed_object_dir)
            continue

        # ------------------------------------------------------------------
        # Load poses from threed_object.npy — pca_scale_matrix and
        # mesh_scale_scalar are stored in each ObjectPoseResult.extras.
        # ------------------------------------------------------------------
        npy_path = os.path.join(threed_object_dir, "threed_object.npy")
        poses_by_key, n_tracker_frames = load_threed_object_poses(
            npy_path, pose_keys, camera_to_world=cam_to_robot,
            extrinsics_override=extrinsics_override,
        )
        # Scoring mode. Explicit rather than inferred from the tracker that
        # wrote the poses: the stored `tracker` field is there to verify the
        # choice after the fact, not to make it silently.
        score_mode = str(cfg.pose.get("score", SCORE_TRUNCATED))
        # Inlier threshold the tracker used — the truncated-RMSE score is only
        # comparable against that same tau. Raw mode never consults it, so skip
        # the lookup rather than log a fallback for an unused number.
        if score_mode == SCORE_TRUNCATED:
            depth_inlier_thresh_m = load_depth_inlier_thresh(
                threed_object_dir,
                default=float(cfg.pose.get("depth_inlier_thresh_m", DEFAULT_DEPTH_INLIER_THRESH_M)),
            )
        else:
            depth_inlier_thresh_m = DEFAULT_DEPTH_INLIER_THRESH_M
        reject_high_rmse_poses(
            poses_by_key, cfg.pose.get("rmse_reject_percentile", None),
            depth_inlier_thresh_m,
            max_pose_score_m=cfg.pose.get("max_pose_score_m",
                                          cfg.pose.get("max_rmse_trunc_m", None)),
            score=score_mode,
        )

        # Extract pca_scale_matrix / mesh_scale_scalar from the first valid pose.
        pca_scale_matrix, mesh_scale_scalar = first_pose_scale(poses_by_key, pose_keys)

        # Write temp OBJ to /tmp to avoid polluting data directories.
        tmp_mesh = tempfile.NamedTemporaryFile(
            mode='wb', dir='/tmp', suffix='_scaled.obj', delete=False
        )
        tmp_mesh.close()
        scaled_mesh_path = make_scaled_mesh_obj(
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

        # Set up output folder
        out_dir = os.path.join(recording_root_from_traj(traj_path), cfg.output.dir)
        if cfg.output.overwrite and os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
            logging.info("Removed existing output dir for clean overwrite: %s", out_dir)
        os.makedirs(out_dir, exist_ok=True)

        # Get camera names from renderer
        cam_names = depth_renderer.get_camera_names()

        # Optionally write each camera's images under the other side's name.
        # D2TDataset pairs cam_left*/cam_right* patches with digit_left_frames/
        # digit_right_frames purely by that name, so swapping here is what flips
        # which real DIGIT each rendered patch is trained against. Nothing about
        # the scene or the render changes — only the filename and manifest key.
        out_names = {name: name for name in cam_names}
        if bool(cfg.simulation.get("swap_sensor_sides", False)):
            if len(cam_names) != 2:
                raise ValueError(
                    f"swap_sensor_sides needs exactly two cameras, got {cam_names}"
                )
            out_names = {cam_names[0]: cam_names[1], cam_names[1]: cam_names[0]}
            logging.info("swap_sensor_sides: writing %s as %s and %s as %s",
                         cam_names[0], cam_names[1], cam_names[1], cam_names[0])

        # Initialize manifest buffers (for .npz)
        manifest = {
            "frame_idx": [],
            "recording_frame_idx": [],
            "timestamp_s": [],
            "pose_source": [],
            "fitness": [],
            "icp_rmse": [],
            "pose_score_m": [],
            "mask_iou": [],
            "tracker": [],
            "pose_success": [],
            "rgb_paths": {out_names[name]: [] for name in cam_names},
            "depth_paths": {out_names[name]: [] for name in cam_names},
        }

        # load timestamps if available
        timestamps_path = os.path.join(recording_root_from_traj(traj_path), cfg.data_layout.timestamps)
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
                        min_mask_iou=float(cfg.pose.get("min_mask_iou", DEFAULT_MIN_MASK_IOU)),
                        depth_inlier_thresh_m=depth_inlier_thresh_m,
                        score=score_mode,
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
                        out_name   = out_names[cam_name]
                        rgb_path   = os.path.join(out_dir, f"{out_name}_{frame_idx:06d}.png")
                        depth_path = os.path.join(out_dir, f"{out_name}_{frame_idx:06d}_depth.png")
                        iio.imwrite(rgb_path, render_output.rgb[cam_name])
                        iio.imwrite(depth_path, render_output.depth_mm[cam_name])
                        cam_rgb_paths[out_name] = rgb_path
                        cam_depth_paths[out_name] = depth_path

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
                    manifest["pose_score_m"].append(float(sel_meta.get("pose_score_m", float("nan"))))
                    manifest["mask_iou"].append(float(sel_meta.get("mask_iou", float("nan"))))
                    manifest["tracker"].append(str(sel_meta.get("tracker", "unknown")))
                    manifest["pose_success"].append(pose_success)
                    for cam_name in cam_names:
                        out_name = out_names[cam_name]
                        manifest["rgb_paths"][out_name].append(cam_rgb_paths.get(out_name, ""))
                        manifest["depth_paths"][out_name].append(cam_depth_paths.get(out_name, ""))

                frame_idx += 1

                if show_viewer:
                    viewer.sync()

                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    rmse_val = sel_meta.get("rmse", float("nan"))
                    logging.info(
                        "frame %d/%d | q=%+.3f | grip=%.1fmm | pose_from=%s | fitness=%s | rmse=%s | pose_score=%.2fmm | success=%s",
                        frame_idx, n_traj_frames,
                        float(joint_traj[traj_idx, 0]),
                        # Realised gel gap, not the actuator command: the fingers are
                        # placed by qpos now, and the ctrl mirror saturates at its
                        # ctrlrange long before the joint does.
                        gripper_width * 1e3,
                        pose_source or "None",
                        None if not np.isfinite(fitness_val) else fitness_val,
                        None if not np.isfinite(rmse_val) else rmse_val,
                        float(sel_meta.get("pose_score_m", float("nan"))) * 1e3,
                        pose_success,
                    )
        logging.info("End of trajectory reached.")

        # ---- Write manifest to NPZ ----
        manifest_path = os.path.join(out_dir, "contact_depth_patches_index.npz")

        manifest_arrays = {
            "frame_idx": np.array(manifest["frame_idx"], dtype=np.int32),
            "recording_frame_idx": np.array(manifest["recording_frame_idx"], dtype=np.int32),
            "timestamp_s": np.array(manifest["timestamp_s"], dtype=np.float64),
            "pose_source": np.array(manifest["pose_source"]),
            "fitness": np.array(manifest["fitness"], dtype=np.float32),
            "icp_rmse": np.array(manifest["icp_rmse"], dtype=np.float32),
            "pose_score_m": np.array(manifest["pose_score_m"], dtype=np.float32),
            "mask_iou": np.array(manifest["mask_iou"], dtype=np.float32),
            "tracker": np.array(manifest["tracker"]),
            "score_mode": score_mode,
            "pose_success": np.array(manifest["pose_success"], dtype=bool),
        }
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
