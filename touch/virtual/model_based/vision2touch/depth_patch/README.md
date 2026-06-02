# depth_patch — gen_touched_depth_patch_real_to_sim

Replays real robot recordings in MuJoCo simulation to generate synthetic RGB-D
images of contact patches as seen by the DIGIT tactile sensor cameras
(`cam_left_digit`, `cam_right_digit`). For each recording the script loads the
real arm trajectory and the tracked object pose, drives the simulation
frame-by-frame, and renders the scene from the fingertip camera viewpoints.

Config: `config/gen_touched_depth_patch_real_to_sim.yaml`
Script: `../scripts/gen_touched_depth_patch_real_to_sim.py`

---

## Config reference

### `data`
| Key | Type | Description |
|-----|------|-------------|
| `root` | str | Root directory; structure: `<type>/<instance>/extracted_*/` |
| `objects` | dict | Which types and instances to process. Keys are object-type subdir names; values are a list of instance names to include, or `null` for all instances of that type. Types not listed are skipped entirely. |
| `extracted_prefix` | str | Prefix that identifies recording subdirs (e.g. `"extracted_"`) |

Example `objects` entry:
```yaml
objects:
  orange: null        # all orange instances
  grapes: [grapes_11] # only grapes_11
```

### `data_layout`
Subpaths within each recording directory.

| Key | Type | Description |
|-----|------|-------------|
| `traj` | str | Path to joint trajectory `.npy` |
| `pose_tracker_dir` | str | Directory containing ICP pose tracker output |
| `pose_tracker_pattern` | str | Filename pattern within `pose_tracker_dir`; `{key}` is replaced with each camera key, e.g. `"{key}_object_pose.npz"` |
| `mesh_dir` | str | Directory to search for the object `.obj` mesh |
| `timestamps` | str | Path to timestamps `.npy` |
| `gripper_widths` | str | Directory containing gripper width data |
| `scale` | str\|null | Path to `.npz` with key `"scale"` (3,); `null` to skip |
| `cam_to_robot` | str\|null | Path to `.npy` (4×4) or `.npz` camera-to-robot transform; applied when `T_robot_from_cad` is absent; `null` to skip |

### `simulation`
| Key | Type | Description |
|-----|------|-------------|
| `xml` | str | MuJoCo scene XML path (see XML requirements below) |
| `object_body` | str | Substring matched (case-insensitive) against body/geom names to locate the object |
| `render_w` / `render_h` | int | Render resolution (pixels) |
| `gripper_min_m` / `gripper_max_m` | float | Gripper calibration limits (metres) |
| `gripper_default` | float | Fallback gripper command when no data present |
| `n_sim_steps` | int | MuJoCo steps per frame (lets gripper actuator settle) |

### `pose`
| Key | Type | Description |
|-----|------|-------------|
| `keys` | list | Camera keys to load poses for, e.g. `["orbbec"]` |
| `rmse_reject_percentile` | int\|null | Frames whose ICP RMSE exceeds this percentile (per trajectory per camera) are treated as missing; `null` to disable |
| `min_fitness` | float | Frames with ICP fitness below this are skipped (`0.0` = no filter) |

### `output`
| Key | Type | Description |
|-----|------|-------------|
| `dir` | str | Name of the output subdir written inside each recording dir |
| `overwrite` | bool | `true`: re-render recordings that already have output; `false`: skip them |
| `save_every` | int | Save every Nth frame (`1` = all frames) |
| `fallback_fps` | float | Assumed frame rate when no timestamps file is found |
| `show_viewer` | bool | `true`: launch passive viewer (real-time); `false`: headless |

---

## Recording data layout

`{recording_dir}` = each matched subdir under `data.root`.

**`{recording_dir}/{data_layout.traj}`**
`.npy`, float, shape `(T, 7)` — robot arm joint positions in degrees or radians
(auto-detected and converted); T = trajectory length.

**`{recording_dir}/{data_layout.pose_tracker_dir}/{data_layout.pose_tracker_pattern.format(key=key)}`**
One `.npz` per camera key from the offline ICP pose tracker. Expected keys:

| Array | Shape | Description |
|-------|-------|-------------|
| `T_robot_from_cad` | (N,4,4) | Object pose in robot/world frame (preferred) |
| `T_camera_from_cad` | (N,4,4) | Object pose in camera frame (fallback when `T_robot_from_cad` absent) |
| `frame_idx` | (N,) | Original frame indices (may be sparse) |
| `icp_fitness` | (N,) | ICP fitness score per frame |

Frames missing from the sparse index are filled with a zero-position
identity-quaternion dummy; their `pose_success` flag is `False`.

> **Coordinate frame:** when `T_robot_from_cad` is present it is used directly
> (already in robot/world frame). Otherwise, if `data_layout.cam_to_robot` is
> set the script applies it to `T_camera_from_cad`. If neither is available,
> `T_camera_from_cad` is used as-is (camera == world frame fallback).

**`{recording_dir}/{data_layout.timestamps}`** *(optional)*
`.npy`, float, shape `(T,)` — wall-clock timestamps in seconds aligned to the
reconstructor frames. When absent, synthetic timestamps at `output.fallback_fps`
are used.

**`{recording_dir}/{data_layout.gripper_widths}/`**
`.npy`, float, shape `(G,)` — gripper width commands in metres.

---

## MuJoCo XML requirements

The scene XML (`simulation.xml`) must contain at minimum:

- **FR3 arm joints** — 7 joints detectable by `choose_arm_mapping()` (e.g. names matching `fr3_joint*`)
- **Gripper actuator** — one actuator detectable by `find_gripper_actuator()`
- **Object body** — a body or geom whose name contains `simulation.object_body` (case-insensitive), controlled via a mocap body or free joint
- **Fingertip cameras** — two cameras named `cam_left_digit` and `cam_right_digit`, attached to the left and right DIGIT sensor fingertips

---

## Outputs — `{recording_dir}/{output.dir}/`

| File | Description |
|------|-------------|
| `{cam}_{idx:06d}.png` | uint8 RGB render (H × W × 3) from each DIGIT camera |
| `{cam}_{idx:06d}_depth.png` | uint16 depth render (H × W), values in millimetres |
| `contact_depth_patches_index.npz` | Index of all saved frames (see below) |

**`contact_depth_patches_index.npz` arrays** (all length N, aligned):

| Key | dtype | Description |
|-----|-------|-------------|
| `frame_idx` | int32 | Sequential counter of saved depth patches (0..N-1) |
| `recording_frame_idx` | int32 | Recording-frame number for this patch (`traj_idx % n_tracker_frames`); use to align depth patches with DIGIT captures |
| `timestamp_s` | float64 | Per-frame timestamp in seconds |
| `pose_source` | str | Which `pose.keys` entry supplied the chosen pose |
| `fitness` | float32 | ICP fitness (NaN when unavailable) |
| `pose_success` | bool | Whether the tracker reported success |
| `rgb_{cam}` | object | Absolute paths to RGB images per camera |
| `depth_{cam}` | object | Absolute paths to depth images per camera |
