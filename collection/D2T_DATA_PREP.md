# D2T Data Preparation Pipeline

End-to-end guide for turning raw Interactive Controller recordings into a
Depth-to-Touch (D2T) training dataset. Each step produces the inputs expected
by the next.

**Prerequisites:** recordings extracted with `touch/dataset/scripts/extract_dataset.py`
(see `collection/README.md`).

---

## Overview

```
Step 1 — Segment    run_sam3_offline.py         → per-camera binary masks
Step 2 — Mesh       create_threed_object_mesh.sh → per-camera mesh.ply
Step 3 — Track      threed_icp_track_object_offline.py → ICP pose trajectories
Step 4 — Render     render_d2t_contact_depth_patches.py → synthetic depth patches
```

---

## Step 1 — SAM3 Segmentation

**Script:** `perception/segmentation/scripts/run_sam3_offline.py`  
**Config:** `perception/segmentation/cfg/run_sam3_offline.yaml`

Segments the object in every frame of every recording using a text prompt.
Writes binary mask PNGs and a `segmentation_masks.npy` summary per recording.

### Config keys to edit

| Key | What to set |
|-----|-------------|
| `input_base` | Root path to your data (e.g. `/d2t_data/fruits`) |
| `objects[].name` | Object type — must match the subdirectory name under `input_base` |
| `objects[].prompt` | Short visual description of the object, e.g. `"brown fuzzy fruit"`, `"yellow fruit"`, `"red fruit with green leaves"` |
| `cameras` | List of `{name, dir}` entries matching the image subdirs in each recording |
| `output_subdir` | Where individual masks are additionaly saved (the script saves to an aggregate segmentation_masks.npy)(default: `segmentation_masks/sam3_output`) |
| `on_loss` | What to do when tracking is lost: `skip` (fill with empty), `interactive` (prompt for a new text cue), or `stop` |


### Run

```bash
python perception/segmentation/scripts/run_sam3_offline.py
```

Override single keys without editing the YAML:

```bash
python perception/segmentation/scripts/run_sam3_offline.py on_loss=interactive cameras=[orbbec]
```

### Output per recording

```
extracted_recording_*/
└── segmentation_masks/sam3_output/
    ├── <camera_name>/
    │   ├── 00000_mask.png          # 0/255 binary uint8
    │   └── …
    └── segmentation_masks.npy      # (N,) array of per-frame dicts
```

---

## Step 2 — SAM3D Mesh Prediction

**Script:** `perception/threed/scripts/create_threed_object_mesh.sh`  
**Config:** `perception/threed/cfg/create_threed_object_mesh.yaml`

Selects the best frames from each recording and runs SAM3D inference to
produce a colored PLY mesh for each camera. Two sub-steps run automatically:

1. `retrieve_closest_frame_with_highest_n_per_camera.py` — picks the reference frame
2. `sam3d/sam3d_infer_collection_best_mesh.py` — runs SAM3D and exports the mesh

### Config keys to edit

| Key | What to set |
|-----|-------------|
| `data_root` | Path to the **specific object type** directory (e.g. `/d2t_data/fruits/banana`) |
| `cams` | Cameras to reconstruct for (e.g. `[orbbec, rs_D405, rs_D435]`) |
| `pipeline_cfg` | Absolute path to your SAM3D checkpoint's `pipeline.yaml` |
| `skip_categories` | Object categories to skip within `data_root` (empty list = process all) |

### Run

```bash
bash perception/threed/scripts/create_threed_object_mesh.sh
# or with a custom config:
bash perception/threed/scripts/create_threed_object_mesh.sh path/to/my_config.yaml
```

### Output per recording

```
extracted_recording_*/
└── threed_object/
    └── <camera_name>/
        └── mesh.ply
```

---

## Step 3 — ICP Pose Tracking

**Script:** `perception/threed/scripts/threed_icp_track_object_offline.py`  
**Config:** `perception/threed/cfg/icp_track_recordings.yaml`

Fits the reconstructed mesh to each depth frame using FPFH global initialization
followed by ICP refinement. Produces per-camera pose trajectories (4×4 matrices)
and quality scores used by the depth patch renderer.

### Config keys to edit

| Key | What to set |
|-----|-------------|
| `data_root` | Root path to your data (e.g. `/d2t_data/fruits`) |
| `objects` | Categories and instances to process. `- banana: null` = all banana instances; `- {orange: [orange_0]}` = specific instance |
| `cameras` | `null` to auto-detect from `metadata.npy`, or explicit list |
| `masks_subdir` | **Must match Step 1 output.** Set to `segmentation_masks/sam3_output` (the default `sam2_output` is for SAM2 runs) |
| `mesh.subdir` | Where `mesh.ply` lives relative to the recording; default `threed_object/orbbec` uses the Orbbec reconstruction |
| `mesh.scale` | Leave at `1.0` — SAM3D bakes scale into vertices before saving |

Rarely need to touch these, but useful when tuning tracking quality:

| Key | Effect |
|-----|--------|
| `icp.voxel_size_fraction` | Downsample density relative to object size (0.04 ≈ 2.8 mm for a 7 cm fruit) |
| `icp.max_corr_dist_fraction` | ICP correspondence search radius (0.12 ≈ 8.4 mm) |
| `icp.num_restarts` | FPFH+RANSAC global init restarts — increase if tracking initializes poorly |
| `pca_scale_ref_camera` | Camera whose scale estimate is shared with the others (default: `orbbec`) |

### Run

```bash
python perception/threed/scripts/threed_icp_track_object_offline.py
```

### Output per recording

```
extracted_recording_*/
├── icp_poses/
│   ├── icp_orbbec.npz       # T_camera_from_cad (N,4,4), fitness (N,), rmse (N,), …
│   ├── icp_rs_D435.npz
│   └── icp_rs_D405.npz
└── threed_object/
    └── threed_object.npy    # merged List[Dict[cam_name, ObjectPoseResult]]
```

---

## Step 4 — Contact Depth Patch Rendering

**Script:** `touch/dataset/scripts/render_d2t_contact_depth_patches.py`  
**Config:** `touch/dataset/cfg/render_d2t_contact_depth_patches.yaml`

Replays each recording in MuJoCo using the ICP poses and recorded gripper widths.
Renders synthetic RGB+depth frames from the DIGIT sensor cameras mounted on the
gripper fingers. Frames with low ICP fitness or high RMSE are skipped automatically.

### Config keys to edit

| Key | What to set |
|-----|-------------|
| `data.root` | Root path to your data (e.g. `/d2t_data/fruits`) |
| `data.objects` | Same format as ICP step: `banana: null` = all instances, `grapes: [grapes_7]` = specific |
| `simulation.xml` | MuJoCo scene XML (must contain the robot, gripper, and object mesh body) |
| `simulation.object_body` | Substring that matches the object body/geom name in the XML (case-insensitive) |
| `pose.keys` | Cameras to pull poses from, in preference order; first camera also provides the mesh |
| `pose.min_fitness` | Minimum ICP fitness to accept a frame (0.2 is a reasonable start) |
| `pose.rmse_reject_percentile` | Reject frames above this RMSE percentile per trajectory (80 keeps the better 80%) |
| `output.overwrite` | `true` to re-render existing output |

### Run

```bash
python touch/dataset/scripts/render_d2t_contact_depth_patches.py
```

### Output per recording

```
extracted_recording_*/
└── contact_depth_patches/
    ├── cam_left_digit_000000.png        # RGB render — left DIGIT
    ├── cam_left_digit_000000_depth.png  # 16-bit depth, values in mm
    ├── cam_right_digit_000000.png       # RGB render — right DIGIT
    ├── cam_right_digit_000000_depth.png
    └── contact_depth_patches_index.npz  # manifest: frame_idx, pose_source, fitness, file paths
```

---

## Full Command Sequence

```bash
# 1. Segment
python perception/segmentation/scripts/run_sam3_offline.py

# 2. Mesh (run once per object type — update data_root in the yaml first)
bash perception/threed/scripts/create_threed_object_mesh.sh

# 3. Track  (update masks_subdir to sam3_output if you ran SAM3)
python perception/threed/scripts/threed_icp_track_object_offline.py

# 4. Render
python touch/dataset/scripts/render_d2t_contact_depth_patches.py
```

All steps are sequential — each depends on the output of the previous one.

---

## Common Pitfalls

- **Wrong `masks_subdir` in ICP config.** The default is `segmentation_masks/sam2_output`.
  Change it to `segmentation_masks/sam3_output` after running SAM3.

- **`mesh.scale` ≠ 1.0 with SAM3D meshes.** SAM3D bakes scale into vertex
  positions before saving. Leave `mesh.scale: 1.0` or ICP will double-apply it.

- **Orbbec depth units.** Orbbec saves depth as float32 millimetres but
  `metadata.npy` records `depth_scale=1.0`. The ICP config overrides this with
  `depth_scale_override.orbbec: 0.001`. Do not remove that override.

- **SAM3D checkpoint path.** `create_threed_object_mesh.yaml` hardcodes
  `pipeline_cfg` to a local mount. Update it if your checkpoint lives elsewhere.
