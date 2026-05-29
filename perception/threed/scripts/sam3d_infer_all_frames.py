"""
Run SAM3D inference on every frame of every recording under a data root.

Frame selection: all frames, skipping the first WARMUP_FRAMES and any already processed.
Output: full SAM3D dict (including mesh) saved as {cam: dict} per-frame .npy.

Output layout:
    {extracted_dir}/sam3D_output_{cam}/per_frame/frame_{idx:06d}.npy
"""
import os
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf

from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
from perception.threed.sam3d_utils import (
    cam_dir_prefix, depth_scale_for, find_extracted_dirs,
    load_intrinsics, read_rgb, read_mask, save_frame_npy,
)

PIPELINE_CFG = "/path/to/sam3d/checkpoints/pipeline.yaml"  # update before running
WARMUP_FRAMES = 30
SKIP_CATEGORIES: set = set()  # e.g. {"berry", "orange"}

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]
ROOT_DIR = input("Data root directory: ").strip()

intr = load_intrinsics(cam)
sam3d = SAM3DPoseEstimator(intr, PIPELINE_CFG, cam)
depth_scale = depth_scale_for(cam)
prefix = cam_dir_prefix(cam)
print("SAM3D initialized")

for base_dir in find_extracted_dirs(ROOT_DIR):
    parts = base_dir.split(os.sep)
    if any(p in SKIP_CATEGORIES for p in parts):
        continue

    rgb_dir    = os.path.join(base_dir, f"{prefix}_color_images")
    depth_path = os.path.join(base_dir, f"{prefix}_depth_data", f"{prefix}_depth_data.npy")
    mask_dir   = os.path.join(base_dir, "sam3_masks")
    out_dir    = os.path.join(base_dir, f"sam3D_output_{cam}", "per_frame")

    if not os.path.isdir(rgb_dir) or not os.path.exists(depth_path):
        continue
    os.makedirs(out_dir, exist_ok=True)

    depth_all = np.load(depth_path, allow_pickle=True)
    rgb_files = sorted(f for f in os.listdir(rgb_dir) if f.endswith((".png", ".jpg", ".jpeg")))
    label = "/".join(parts[-3:])
    print(f"\n{label} ({len(rgb_files)} frames)")

    for idx, fname in enumerate(rgb_files):
        out_path = os.path.join(out_dir, f"frame_{idx:06d}.npy")
        if os.path.exists(out_path) or idx < WARMUP_FRAMES:
            continue

        rgb = read_rgb(os.path.join(rgb_dir, fname), cam)
        if rgb is None:
            continue

        mask = read_mask(os.path.join(mask_dir, f"{idx:05d}_mask.png"))
        if mask is None:
            continue

        result = sam3d.update(color=rgb, mask=mask, depth=depth_all[idx], depth_scale=depth_scale)
        save_frame_npy(out_path, cam, result)
        print(f"  [{idx:04d}] saved")

print("\nDone.")
