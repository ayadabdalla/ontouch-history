# icp_track_recordings

Offline ICP-based object pose tracking — supports different objects, multi-camera views.

It depends on segmentation — masks must already exist. For each camera in a recording, the masked depth is back-projected to a point cloud and aligned to a CAD/mesh model via ICP, producing a 4×4 pose per frame in camera frame (and optionally robot frame).

Config is loaded from `../conf/icp_track_recordings.yaml`.

## Input

Collected recordings with RGB-D frames and segmentation masks. Per-recording metadata (`metadata/metadata.npy`) is read automatically to obtain:

- `cameras_used` — which cameras to run (unless overridden in cfg)
- `camera_to_robot_extrinsics` — dict keyed by camera name → cam→robot 4×4
- `depth_scale` — dict keyed by camera name → depth multiplier (raw_uint16 × scale = metres)

**Mesh (required)** — a CAD/mesh file (`.obj`, `.ply`, etc.) must exist at the path resolved by `cfg.mesh.subdir` + `cfg.mesh.filename` inside each recording directory. The script skips any recording where the mesh is missing.

**Mesh scale** — the mesh is converted to metres via a scale scalar. Two sources, in priority order:

1. `cfg.mesh.scale_path` — path (relative to the recording dir) to a `.npy`, `.npz`, or `.json` file that stores the scale value; loaded per recording.
2. `cfg.mesh.scale` — fallback constant in the config.

After loading, the script additionally auto-fits the CAD point cloud to the observed depth cloud using per-axis PCA scaling (computed on the `pca_scale_frame`-th valid observation, default 5). This corrects for moderate inaccuracies in the mesh scale without manual tuning.

## Output

Two files per recording:

**1. Per-camera NPZ** at `<recording_dir>/<output_subdir>/<camera>_object_pose.npz`:

| Key | Shape | Description |
|-----|-------|-------------|
| `T_camera_from_cad` | (N,4,4) | pose per frame in camera frame |
| `T_robot_from_cad` | (N,4,4) | pose per frame in robot frame *(optional)* |
| `centroid_in_camera` | (N,3) | object centroid in camera frame |
| `icp_fitness` | (N,) | ICP fitness score per frame |
| `icp_rmse` | (N,) | ICP inlier RMSE per frame |
| `frame_idx` | (N,) | original frame index in the file list |
| `mesh_path` | str | mesh file used |
| `cad_centroid_in_mesh_frame` | (3,) | mesh centroid before centering |
| `cam2robot` | (4,4) | camera-to-robot extrinsic used *(optional)* |

A copy of the resolved config is saved alongside each NPZ as `<npz>.config.yaml`.

**2. `<recording_dir>/threed_object_poses/threed_object_poses.npy`**

`List[Dict[cam_name, ObjectPoseResult]]` of length F (total recording frames). Same contract as the online controller — frames with no valid pose have an empty or absent camera entry in the dict. This file supersedes the live `threed_object_poses` written by the interactive controller.

---

# run_threed_object_poses.sh

End-to-end pipeline that produces a vertex-colored SAM3D mesh and pose for the
single clearest-view frame of each recording.

```
./run_threed_object_poses.sh [path/to/threed_object_poses.yaml]
```

Defaults to `../conf/threed_object_poses.yaml`. Edit `data_root`,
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

Scores every frame per camera by distance-normalised mask coverage
(`n_valid_pixels × mean_depth_metres²`) and writes the winning index to
`threed_object/best_frames.json`. Skipped if that file already exists for a recording.

**Step 2 — SAM3D inference + mesh export** (`sam3d/sam3d_infer_collection_best_mesh.py`)

Reads `best_frames.json`, runs SAM3D on that one frame, and saves the output.
Skipped if `mesh.ply` already exists for a recording.

## Output

```
extracted_recording_<unix_ts>/
└── threed_object_poses/
    └── {cam}/
        ├── mesh.ply    vertex-colored triangle mesh (trimesh PLY)
        └── pose.npz    translation, rotation, scale from SAM3D
```

`threed_object_poses/` is defined in [collection/README.md](../../../collection/README.md)
as the canonical location for 3D object pose data derived from a recording.
