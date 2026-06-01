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
