"""
Run SAM3D inference on the single clearest-view frame per recording.

Frame selection: the frame with the highest distance-normalised mask coverage,
as determined by best_frame_per_camera/best_frames.json.
Output: full SAM3D dict saved as {cam: dict} per-frame .npy.

Output layout:
    {extracted_dir}/sam3D_output_{cam}/per_frame/frame_{idx:06d}.npy
"""
import os
from pathlib import Path

import numpy as np

from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
from perception.threed.sam3d_utils import (
    cam_dir_prefix, depth_scale_for, find_extracted_dirs,
    load_best_frame_idx, load_intrinsics, read_rgb, read_mask, save_frame_npy,
)

PIPELINE_CFG = "/path/to/sam3d/checkpoints/pipeline.yaml"  # update before running
SKIP_CATEGORIES: set = set()  # e.g. {"berry", "orange"}

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]
ROOT_DIR = input("Data root directory: ").strip()

intr = load_intrinsics(cam)
sam3d = SAM3DPoseEstimator(intr, PIPELINE_CFG, cam)
depth_scale = depth_scale_for(cam)
prefix = cam_dir_prefix(cam)
print("SAM3D initialized")

found = skipped = 0

for base_dir in find_extracted_dirs(ROOT_DIR):
    parts = base_dir.split(os.sep)
    if any(p in SKIP_CATEGORIES for p in parts):
        continue

    frame_idx = load_best_frame_idx(base_dir, cam)
    if frame_idx is None:
        continue

    rgb_dir    = os.path.join(base_dir, f"{prefix}_color_images")
    depth_path = os.path.join(base_dir, f"{prefix}_depth_data", f"{prefix}_depth_data.npy")
    mask_dir   = os.path.join(base_dir, "sam3_masks")
    out_dir    = os.path.join(base_dir, f"sam3D_output_{cam}", "per_frame")
    out_path   = os.path.join(out_dir, f"frame_{frame_idx:06d}.npy")

    if not os.path.isdir(rgb_dir) or not os.path.exists(depth_path):
        continue
    if os.path.exists(out_path):
        skipped += 1
        continue
    os.makedirs(out_dir, exist_ok=True)

    rgb_files = sorted(f for f in os.listdir(rgb_dir) if f.endswith((".png", ".jpg", ".jpeg")))
    if frame_idx >= len(rgb_files):
        print(f"[warn] {base_dir}: frame_idx={frame_idx} out of range")
        continue

    rgb = read_rgb(os.path.join(rgb_dir, rgb_files[frame_idx]), cam)
    if rgb is None:
        continue

    mask = read_mask(os.path.join(mask_dir, f"{frame_idx:05d}_mask.png"))
    if mask is None:
        continue

    depth_all = np.load(depth_path, allow_pickle=True)
    result = sam3d.update(color=rgb, mask=mask, depth=depth_all[frame_idx], depth_scale=depth_scale)
    save_frame_npy(out_path, cam, result)
    label = "/".join(parts[-3:])
    print(f"[{label}] frame {frame_idx:04d} saved")
    found += 1

print(f"\nDone — saved: {found}, skipped (exists): {skipped}")
