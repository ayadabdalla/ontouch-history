This README documents scripts in this directory.

# threed_icp_track_object_offline.py

Offline ICP-based object pose tracking — supports different objects, multi-camera views.

It depends on segmentation — masks must already exist. For each camera in a recording, the masked depth is back-projected to a point cloud and aligned to a CAD/mesh model via ICP, producing a 4×4 pose per frame in camera frame (and optionally robot frame).

Config is loaded from `../cfg/icp_track_recordings.yaml`.

## Input

Collected recordings with RGB-D frames and segmentation masks. Per-recording metadata (`metadata/metadata.npy`) is read automatically to obtain:

- `cameras_used` — which cameras to run (unless overridden in cfg)
- `camera_extrinsics` (or `camera_to_robot_extrinsics`, checked first) — dict keyed by camera name → cam→robot 4×4. The interactive collection script writes the former; an identity matrix there means the camera was uncalibrated and is treated as missing. If none can be resolved (metadata, then `cfg.cam2robot_fallback`), the run **fails** rather than silently writing camera-frame-only poses.
- `depth_scale` — dict keyed by camera name → depth multiplier (raw_uint16 × scale = metres)

**Mesh (required)** — a CAD/mesh file (`.obj`, `.ply`, etc.) must exist at the path resolved by `cfg.mesh.subdir` + `cfg.mesh.filename` inside each recording directory. The script skips any recording where the mesh is missing.

**Mesh scale** — the mesh is converted to metres via a scale scalar. Two sources, in priority order:

1. `cfg.mesh.scale_path` — path (relative to the recording dir) to a `.npy`, `.npz`, or `.json` file that stores the scale value; loaded per recording.
2. `cfg.mesh.scale` — fallback constant in the config.

After loading, the script additionally auto-fits the CAD point cloud to the observed depth cloud using per-axis PCA scaling (computed on the `pca_scale_frame`-th valid observation, default 5). This corrects for moderate inaccuracies in the mesh scale without manual tuning.

## Output

Two files written to `<recording_dir>/threed_object/`:

**`threed_object.npy`** — `List[Dict[cam_name, ObjectPoseResult]]` of length F (total recording
frames). Same contract as the online controller — frames with no valid pose have an empty or absent
camera entry in the dict. This file supersedes the live `threed_object_poses` written by the
interactive controller.

**`icp_config.yaml`** — copy of the resolved config, so hyperparameters are traceable per recording.

<br>

## ════════════════════════════════════════════════════════════════

<br>

# create_threed_object_mesh.sh

End-to-end pipeline that produces a vertex-colored SAM3D mesh and scale for the
single clearest-view frame of each recording.

```
./create_threed_object_mesh.sh [path/to/create_threed_object_mesh.yaml]
```

Defaults to `../cfg/create_threed_object_mesh.yaml`. Edit `data_root`,
`cams`, `pipeline_cfg`, and `skip_categories` there before running.

## Prerequisites

Each `extracted_recording_*/` must already have:

| directory / file | produced by |
|-----------------|-------------|
| `{cam}_color_images/` | `touch/dataset/scripts/extract_dataset.py` |
| `{cam}_depth_data/{cam}_depth_data.npy` | `touch/dataset/scripts/extract_dataset.py` |
| `segmentation_masks/segmentation_masks.npy` | `extract_dataset.py` (live masks) or `run_sam2_offline.py` / `run_sam3_offline.py` (offline) |

## Steps

**Step 1 — Best-frame selection** (`retrieve_closest_frame_with_highest_n_per_camera.py`)

For every extracted recording and each camera (orbbec, rs_D405, rs_D435), finds the
frame with the highest distance-normalised mask coverage and saves the corresponding
color image, depth array, and mask to `threed_object/`. Skipped if `best_frames.json`
already exists for a recording.

*Frame window* — `frame_start` / `frame_end` (frame indices, end exclusive, `frame_end:
null` for "to the end") confine the search to one stretch of the recording. Nothing in
the rule below knows what the object is doing at a given point in a recording: it will
pick a frame from the middle of a grasp, where the gripper hides half the object, if
that frame is the closest one with a large enough mask. Naming the stretch where the
object is presented to the camera is the direct way to say which frames are candidates
at all. Frames outside the window have their mask size zeroed, which is exactly how a
frame the segmenter found nothing in is already treated — so the reference "largest
visible" size, the eligibility gate, the frames whose depth gets decoded, and the
largest-mask fallback all narrow to the window, and the frame index written to
`best_frames.json` stays an absolute index into the recording. The window applies to
every recording under `data_root` and every camera, so it only means anything if they
share a phase structure; a camera with no masked frame inside it is skipped with a
warning rather than falling back to frame 0.

*Scoring* — raw mask pixel count is proportional to 1/d² (perspective projection), so
a frame where the object is close to the camera wins trivially even if the view is
poor. This is corrected by weighting each frame's pixel count by the squared mean
depth of the masked region:

```
score(t) = n_valid(t) × mean_depth_meters(t)²
```

where `n_valid(t)` is the number of mask pixels with a valid (>0) depth reading at
frame `t`. This approximates the solid-angle coverage of the object independent of
camera–object distance.

*Blur gating* — among frames whose score is close to the best, the winner must also
be sharp: blur is measured as the variance of the Laplacian of the grayscale color
image, **pooled only over pixels the mask actually covers** (`blur_mask_pad_px`
padding is applied only to give the Laplacian convolution context near the mask
boundary — it is not part of the pooled region). Two cruder versions were tried and
both failed in practice:

- Whole-frame variance — static, high-contrast background (robot arm, tripod,
  black/white background) produces a large Laplacian response regardless of whether
  the object itself is motion-blurred, so the object's own blur gets swamped whenever
  its mask is a small fraction of the frame.
- Cropping to the mask's bounding box (without masking within the crop) — a
  rectangular bbox around a non-rectangular mask still includes plenty of background
  right next to the object (e.g. a bright gripper LED sitting just outside a round
  fruit's silhouette but inside its bbox), which alone was enough to make an
  actually-blurry frame register as the sharpest in its pool.

"Sharp enough" is relative, not a fixed constant: sharpness is measured for every
candidate in the combined pool (close-score set + widened score-order set), and a
candidate must reach at least `blur_relative_fraction` (default 0.85) of the pool's
best sharpness — with an absolute `blur_abs_floor` sanity check for degenerate crops —
to be accepted. Absolute variance-of-Laplacian isn't comparable across
cameras/resolutions or tiny mask crops (some are <50px), so a universal absolute
threshold either rejects nothing or rejects everything depending on the recording.
0.85 was picked empirically: 0.6 let through a frame that was only ~68% as sharp as
a genuinely-sharp frame sitting a few candidates further down the pool, and was
visually still blurry. Blurry candidates are skipped in favor of the next-best score,
then the next-best score tier, before finally falling back to the sharpest frame
available. Tunable via `blur_max_candidates`, `blur_relative_fraction`,
`blur_abs_floor`, and `blur_mask_pad_px` in the config.

*Assumption — no minimum-range gate* — the score formula and the "prefer closest
perspective" tie-break both favor frames where the object is close to the camera, but
nothing checks that distance against each depth engine's rated minimum working range
(per official docs: orbbec ~500mm, rs_D435 ~280mm, rs_D405 ~70mm — see `MIN_DEPTH` in
`collection/cfg/interactive_controller_cfg.yaml`). Depth readings closer than that are
typically noisy/unreliable rather than absent, so they are not caught by the
`depth_m > 0` validity check. This script currently assumes recordings don't push the
object closer than each camera's reliable range; if that assumption breaks, add an
explicit per-camera minimum-depth gate.

**Step 2 — SAM3D inference + mesh export** (`sam3d/sam3d_infer_collection_best_mesh.py`)

Reads `best_frames.json`, runs SAM3D on that one frame, and saves the output.
Skipped if `mesh.ply` already exists for a recording.

## Output

```
extracted_recording_<unix_ts>/
└── threed_object/
    ├── best_frames.json    frame index + score per camera (Step 1)
    └── {cam}/
        ├── mesh.ply    vertex-colored triangle mesh (trimesh PLY)
        └── scale.npz   mesh scale from SAM3D
```
