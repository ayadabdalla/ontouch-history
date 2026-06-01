"""
Run SAM3D inference on individual frames and save color-preserving mesh outputs.

Frame selection: all frames in a flat images/ + masks/ directory.
Output: per-frame subdirectory with pointcloud, vertex-colored mesh, and pose.

Output layout:
    {out_dir}/frame_{id}/pointcloud.ply
    {out_dir}/frame_{id}/mesh.ply
    {out_dir}/frame_{id}/scale.npz

Expected input layout:
    {base_dir}/images/image_{id}.png
    {base_dir}/masks/mask_{id}.png
    {base_dir}/images/depth_{id}.npy
"""
import os

import numpy as np
from omegaconf import OmegaConf

from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
from perception.threed.sam3d_utils import (
    cam_dir_prefix, depth_scale_for, load_intrinsics,
    read_mask, read_rgb, save_colored_mesh, save_pointcloud, save_scale_npz,
)

PIPELINE_CFG = "/path/to/sam3d/checkpoints/pipeline.yaml"  # update before running

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]
BASE_DIR = input("Base directory (contains images/ and masks/): ").strip()

RGB_DIR = os.path.join(BASE_DIR, "images")
MASK_DIR = os.path.join(BASE_DIR, "masks")
OUT_DIR  = os.path.join(BASE_DIR, "sam3D_output")
os.makedirs(OUT_DIR, exist_ok=True)

intr = load_intrinsics(cam)
sam3d = SAM3DPoseEstimator(intr, PIPELINE_CFG, cam)
depth_scale = depth_scale_for(cam)
print("SAM3D initialized")

rgb_files = sorted(f for f in os.listdir(RGB_DIR) if f.endswith((".png", ".jpg", ".jpeg")))
processed = skipped = 0

for fname in rgb_files:
    frame_id = os.path.splitext(fname)[0].split("_")[-1]
    frame_dir = os.path.join(OUT_DIR, f"frame_{frame_id}")
    os.makedirs(frame_dir, exist_ok=True)

    rgb = read_rgb(os.path.join(RGB_DIR, f"image_{frame_id}.png"), cam)
    if rgb is None:
        skipped += 1
        continue

    mask = read_mask(os.path.join(MASK_DIR, f"mask_{frame_id}.png"))
    if mask is None:
        skipped += 1
        continue

    depth = np.load(os.path.join(RGB_DIR, f"depth_{frame_id}.npy"))
    z = depth.astype("float32") / depth_scale
    z[(~np.isfinite(z)) | (z <= 0) | (z > 3.0)] = 0.0
    if not np.any(mask & (z > 0)):
        skipped += 1
        continue

    intr_vals = intr.intrinsic_matrix
    fx, fy = intr_vals[0, 0], intr_vals[1, 1]
    cx, cy = intr_vals[0, 2], intr_vals[1, 2]
    save_pointcloud(frame_dir, depth, mask, fx, fy, cx, cy, depth_scale)

    result = sam3d.update(color=rgb, mask=mask, depth=depth, depth_scale=depth_scale)
    if result.mesh is None:
        skipped += 1
        continue

    save_colored_mesh(frame_dir, result)
    save_scale_npz(frame_dir, result)
    processed += 1
    print(f"[{frame_id}] saved")

print(f"\nDone — processed: {processed}, skipped: {skipped}")
print(f"Output: {OUT_DIR}")
