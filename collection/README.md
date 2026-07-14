# collection/

`collection/` contains scripts for
collecting synchronized robot, vision, and tactile data. Each collection
mechanism has its own data contract — what it saves, in what format, and how
downstream tools expect to read it.

New collection mechanisms can be added alongside the existing one; they do not
need to share the same NPZ schema, but they should expose a `DiscoveryProtocol` in `touch\dataset\discovery`, since our repo is touch first, so datasets can consume their recordings.

---

## Mechanism 1 — Interactive Controller

**Script:** `collection/scripts/robot_3d_interactive_control_cv2.py`

Collects data during human-in-the-loop interactive experiments. The operator
drives the robot via keyboard and mouse.

Each experiment produces one object folder. Its contents are built in three stages:

```
<save_dir>/
└── <object_name>_<N>/
    ├── recording_<unix_ts>.npz            ← raw recording (controller)
    └── extracted_recording_<unix_ts>/     ← extracted from NPZ (extract_dataset.py)
        └── contact_depth_patches/                   ← D2T depth patch renders — only for D2T dataset (gen_touched_depth_patch_real_to_sim.py)
```

### Raw Recording — `recording_<unix_ts>.npz`

Written by the controller during collection. **F** = total frames recorded.

Keys marked **offline-replaceable** may be overwritten by a post-processing script;
the key name and dtype contract remain the same regardless of which script last wrote them.

| key | dtype | source |
|-----|-------|--------|
| `timestamps` | float64 [F] | controller |
| `robot_poses` | float64 [F, 4, 4] | controller |
| `robot_joint_states` | float64 [F, 7] | controller |
| `gripper_widths` | float64 [F] | controller |
| `active_camera` | str [F] | controller |
| `digit_right_frames` | uint8 [F, H, W, 3] — BGR | controller |
| `digit_left_frames` | uint8 [F, H, W, 3] — BGR | controller |
| `segmentation_masks` | object [F] — each element: `Dict[cam_name, ndarray [H, W]]` or `None` | controller (live SAM2) — **offline-replaceable** via `run_sam2_offline.py` or `run_sam3_offline.py` |
| `segmentation_points` | object [F] — each element: `Dict[cam_name, List[Tuple[int, int]]]` or `None` | controller |
| `threed_object_poses` | object [F] — each element: `Dict[cam_name, ObjectPoseResult]` (`pose_matrix` float64 [4,4], `mesh`, `extras`) | controller (`pose_estimator: icp` → `RGBDObjectPoseEstimator`; `pose_estimator: sam3d` → `SAM3DPoseEstimator`) — **offline-replaceable** by any script that writes `Dict[cam_name, ObjectPoseResult]` to this key (e.g. `icp_track_recordings.py`). **Note:** `pose_estimator: sam3d` recording is not yet fully implemented — SAM3D outputs (including the `mesh` field) are computed per frame but not written to the NPZ yet. SAM3D is also too slow for real-time collection; prefer ICP during collection and run SAM3D offline if needed. |
| `orbbec_color_images` | uint8 [F, H, W, 3] — BGR | controller (if Orbbec enabled) |
| `orbbec_depth_data` | uint16 [F, H, W] — raw depth in mm | controller (if Orbbec enabled) |
| `rsD435_color_images` | uint8 [F, H, W, 3] — RGB | controller (if RealSense D435 enabled) |
| `rsD435_depth_data` | uint16 [F, H, W] — raw depth, apply `rsD435_depth_scale` to get metres | controller (if RealSense D435 enabled) |
| `rsD435_depth_scale` | float [F] | controller (if RealSense D435 enabled) |
| `rsD405_color_images` | uint8 [F, H, W, 3] — RGB | controller (if RealSense D405 enabled) |
| `rsD405_depth_data` | uint16 [F, H, W] — raw depth, apply `rsD405_depth_scale` to get metres | controller (if RealSense D405 enabled) |
| `rsD405_depth_scale` | float [F] | controller (if RealSense D405 enabled) |
| `metadata` | dict — `total_frames`, `recording_duration`, `cameras_used`, `realsense_serials`, `camera_extrinsics`, `config` | controller |


### Extracted Recording — `extracted_recording_<unix_ts>/`

Run `touch/dataset/scripts/extract_dataset.py` on the raw NPZ to produce this directory.
Each array key becomes a sub-directory; image arrays are written as individual RGB PNGs.

```
extracted_recording_<unix_ts>/
├── digit_right_frames/      RIGHT DIGIT images — 00000.png … (RGB uint8)
├── digit_left_frames/       LEFT  DIGIT images — 00000.png … (RGB uint8)
├── timestamps/              timestamps.npy
├── robot_poses/             robot_poses.npy
├── robot_joint_states/      robot_joint_states.npy
├── gripper_widths/          gripper_widths.npy
├── active_camera/           active_camera.txt
├── segmentation_masks/      segmentation_masks.npy
├── segmentation_points/     segmentation_points.npy
├── threed_object_poses/     threed_object_poses.npy
├── orbbec_color_images/     00000.png …  (if Orbbec enabled)
├── orbbec_depth_data/       orbbec_depth_data.npy
├── rsD435_color_images/     00000.png …  (if RealSense D435 enabled)
├── rsD435_depth_data/       rsD435_depth_data.npy
├── rsD435_depth_scale/      rsD435_depth_scale.npy
├── rsD405_color_images/     00000.png …  (if RealSense D405 enabled)
├── rsD405_depth_data/       rsD405_depth_data.npy
├── rsD405_depth_scale/      rsD405_depth_scale.npy
└── contact_depth_patches/             see below  (D2T dataset only)
```

### D2T Depth Patch Renders — `contact_depth_patches/`

> Only present when building the Depth-to-Touch (D2T) dataset.

Added to the extracted recording by `gen_touched_depth_patch_real_to_sim.py`.
**M** entries are saved (M ≤ F — frames with no valid ICP pose are skipped).

```
contact_depth_patches/
├── cam_left_digit_<N:06d>.png
├── cam_left_digit_<N:06d>_depth.png    16-bit PNG, values in mm
├── cam_right_digit_<N:06d>.png
├── cam_right_digit_<N:06d>_depth.png   16-bit PNG, values in mm
└── contact_depth_patches_index.npz
```

#### Camera / sensor side mapping

| device key | physical side | paired virtual camera |
|-----------|--------------|----------------------|
| `digit_right_frames` (`DIGIT_SERIALS.right`) | **RIGHT** finger | `cam_right_digit` |
| `digit_left_frames` (`DIGIT_SERIALS.left`)  | **LEFT**  finger | `cam_left_digit`  |


#### `contact_depth_patches_index.npz`

| field | dtype | description |
|-------|-------|-------------|
| `frame_idx` | int32 [M] | sequential render index 0 … M-1 |
| `recording_frame_idx` | int32 [M] | original recording frame used for this render |
| `timestamp_s` | float64 [M] | wall-clock timestamp (seconds) |
| `pose_source` | str [M] | ICP key that provided the accepted pose |
| `fitness` | float32 [M] | ICP fitness score (higher = better overlap) |
| `icp_rmse` | float32 [M] | ICP point-to-point RMSE |
| `pose_success` | bool [M] | whether pose estimation succeeded |
| `rgb_{cam_name}` | object [M] | absolute path to the RGB render PNG |
| `depth_{cam_name}` | object [M] | absolute path to the depth render PNG |
