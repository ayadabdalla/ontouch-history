# touch/dataset/scripts

Dataset preparation scripts for the interactive-controller collection format.

---

## run_threed_object_poses.sh

End-to-end pipeline that produces a vertex-colored SAM3D mesh and pose for the
single clearest-view frame of each recording.

```
./run_threed_object_poses.sh [path/to/threed_object_poses.yaml]
```

Defaults to `touch/dataset/conf/threed_object_poses.yaml`. Edit `data_root`,
`cams`, `pipeline_cfg`, and `skip_categories` there before running.

### Prerequisites

Each `extracted_recording_*/` must already have:

| directory / file | produced by |
|-----------------|-------------|
| `{cam}_color_images/` | `extract_dataset.py` |
| `{cam}_depth_data/{cam}_depth_data.npy` | `extract_dataset.py` |
| `segmentation_masks/segmentation_masks.npy` | `extract_dataset.py` (live masks) or `run_sam2_offline.py` / `run_sam3_offline.py` (offline) |

### Steps

**Step 1 — Best-frame selection** (`retrieve_closest_frame_with_highest_n_per_camera.py`)

Scores every frame per camera by distance-normalised mask coverage
(`n_valid_pixels × mean_depth_metres²`) and writes the winning index to
`best_frame_per_camera/best_frames.json`. Skipped if that directory already
exists for a recording.

**Step 2 — SAM3D inference + mesh export** (`perception/threed/scripts/sam3d_infer_collection_best_mesh.py`)

Reads `best_frames.json`, runs SAM3D on that one frame, and saves the output.
Skipped if `mesh.ply` already exists for a recording.

### Output

Both files are written under the existing `threed_object_poses/` directory:

```
extracted_recording_<unix_ts>/
└── threed_object_poses/
    └── {cam}/
        ├── mesh.ply    vertex-colored triangle mesh (trimesh PLY)
        └── pose.npz    translation, rotation, scale from SAM3D
```

### Relation to the collection data contract

`threed_object_poses/` is defined in [collection/README.md](../../../collection/README.md)
as the canonical location for 3D object pose data derived from a recording.

| file | written by | content |
|------|-----------|---------|
| `threed_object_poses/threed_object_poses.npy` | `extract_dataset.py` (raw) or `icp_track_recordings.py` (offline) | `List[Dict[cam, ObjectPoseResult]]`, one entry per recording frame |
| `threed_object_poses/{cam}/mesh.ply` | this pipeline (one per entry in `cams`) | SAM3D mesh for the single best frame |
| `threed_object_poses/{cam}/pose.npz` | this pipeline (one per entry in `cams`) | SAM3D pose for the single best frame |

This pipeline adds a per-camera mesh artifact alongside the existing per-frame
pose array. It does **not** overwrite `threed_object_poses.npy`.
