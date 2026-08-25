"""
Run SAM3D inference on the best frame per recording and save the colored mesh.

Reads best_frames.json (produced by retrieve_closest_frame_with_highest_n_per_camera.py).
Outputs per-recording to {base_dir}/threed_object/{cam}/:
    mesh.ply   — vertex-colored mesh
    scale.npz  — mesh scale

Config (touch/dataset/cfg/create_threed_object_mesh.yaml):
    data_root, cams, pipeline_cfg, skip_categories, overwrite
"""
import os
import sys

import numpy as np
from omegaconf import OmegaConf

from core.frame_stream import open_frame_reader
from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
from perception.threed.sam3d_utils import (
    cam_dir_prefix, depth_scale_for, find_extracted_dirs,
    load_best_frame_idx, load_intrinsics, read_rgb,
    save_colored_mesh, save_scale_npz,
)

_DEFAULT_CFG = os.path.join(
    os.path.dirname(__file__), "..", "..", "cfg", "create_threed_object_mesh.yaml"
)
cfg = OmegaConf.load(sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_CFG)

DATA_ROOT       = cfg.data_root
CAMS            = list(OmegaConf.to_container(cfg.cams, resolve=True))
PIPELINE_CFG    = cfg.pipeline_cfg
SKIP_CATEGORIES = set(OmegaConf.to_container(cfg.skip_categories, resolve=True))
OVERWRITE       = bool(OmegaConf.select(cfg, "overwrite", default=False))

sam3d_per_cam = {}
for cam in CAMS:
    intr = load_intrinsics(cam)
    sam3d_per_cam[cam] = (SAM3DPoseEstimator(intr, PIPELINE_CFG, cam), depth_scale_for(cam), cam_dir_prefix(cam))
print(f"SAM3D initialized for: {CAMS}")

found = skipped = no_entry = no_inputs = 0

for base_dir in find_extracted_dirs(DATA_ROOT):
    parts = base_dir.split(os.sep)
    label = "/".join(parts[-3:])
    if any(p in SKIP_CATEGORIES for p in parts):
        continue

    seg_path = os.path.join(base_dir, "segmentation_masks", "segmentation_masks.npy")
    if not os.path.exists(seg_path):
        print(f"[skip] {label}: no segmentation_masks.npy")
        no_inputs += len(sam3d_per_cam)
        continue
    seg_data = np.load(seg_path, allow_pickle=True)

    for cam, (sam3d, depth_scale, prefix) in sam3d_per_cam.items():
        frame_idx = load_best_frame_idx(base_dir, cam)
        if frame_idx is None:
            # Step 1 wrote no entry for this camera in this recording — it found
            # no mask for it, or none inside its frame_start/frame_end window.
            # Silence here reads as "nothing to do" and hides a whole recording.
            print(f"[skip] {label} [{cam}]: no '{cam}' entry in best_frames.json "
                  f"(re-run step 1 for this camera)")
            no_entry += 1
            continue

        out_dir  = os.path.join(base_dir, "threed_object", cam)
        ply_path = os.path.join(out_dir, "mesh.ply")
        if not OVERWRITE and os.path.exists(ply_path):
            skipped += 1
            continue

        rgb_dir    = os.path.join(base_dir, f"{prefix}_color_images")
        depth_path = os.path.join(base_dir, f"{prefix}_depth_data", f"{prefix}_depth_data.npy")

        if not os.path.isdir(rgb_dir) or not os.path.exists(depth_path):
            missing = "color images" if not os.path.isdir(rgb_dir) else "depth array"
            print(f"[skip] {label} [{cam}]: no {missing} ({prefix})")
            no_inputs += 1
            continue

        rgb_files = sorted(f for f in os.listdir(rgb_dir) if f.endswith((".png", ".jpg", ".jpeg")))
        if frame_idx >= len(rgb_files):
            print(f"[warn] {base_dir} [{cam}]: frame_idx={frame_idx} out of range")
            continue

        rgb = read_rgb(os.path.join(rgb_dir, rgb_files[frame_idx]), cam)
        if rgb is None:
            print(f"[skip] {label} [{cam}]: unreadable color image "
                  f"{rgb_files[frame_idx]}")
            no_inputs += 1
            continue

        frame_masks = seg_data[frame_idx]
        mask_raw = frame_masks.get(cam) if isinstance(frame_masks, dict) else None
        if mask_raw is None:
            print(f"[skip] {label} [{cam}]: no mask on frame {frame_idx}")
            no_inputs += 1
            continue
        mask = (mask_raw > 0)

        # Read just this one frame instead of loading the array: object-dtype depth
        # keys are a pickle of per-pixel Python floats (~15 GB for orbbec), which
        # takes tens of GB of PyObjects to unpickle. See frame_stream.
        with open_frame_reader(depth_path) as reader:
            depth = reader.frame(frame_idx)

        result = sam3d.update(color=rgb, mask=mask, depth=depth, depth_scale=depth_scale)

        if result.mesh is None:
            print(f"[warn] {base_dir} [{cam}]: no mesh returned")
            continue

        os.makedirs(out_dir, exist_ok=True)
        save_colored_mesh(out_dir, result)
        save_scale_npz(out_dir, result)

        print(f"[{label}] [{cam}] frame {frame_idx:04d} saved → threed_object/{cam}/")
        found += 1

print(f"\nDone — saved: {found}, skipped (exists): {skipped}, "
      f"no best-frame entry: {no_entry}, missing inputs: {no_inputs}")
