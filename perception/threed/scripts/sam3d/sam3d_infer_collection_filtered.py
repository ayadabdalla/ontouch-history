"""
Run SAM3D inference on collection recordings with quality-based frame filtering.

Frame selection: all frames, but skip any that fail:
  - Too few foreground mask pixels
  - Too few valid depth pixels under the mask
  - First SKIP_FIRST_N frames of the recording (object not yet settled)

Output: lightweight — mesh and glb stripped to reduce file size.

Output layout:
    {extracted_dir}/sam3D_output_{cam}/per_frame/frame_{idx:06d}.npy
"""
import os

import numpy as np

from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
from perception.threed.sam3d_utils import (
    cam_dir_prefix, depth_scale_for,
    find_extracted_dirs, frame_passes_quality,
    load_intrinsics, read_mask, read_rgb, save_frame_npy,
)

PIPELINE_CFG  = "/path/to/sam3d/checkpoints/pipeline.yaml"  # update before running
SKIP_FIRST_N  = 30
MIN_MASK_PIX  = 50
MIN_DEPTH_PIX = 20
STRIP_KEYS    = {"mesh", "glb"}

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]
ROOT_DIR = input("Root recordings directory: ").strip()

intr = load_intrinsics(cam)
sam3d = SAM3DPoseEstimator(intr, PIPELINE_CFG, cam)
depth_scale = depth_scale_for(cam)
prefix = cam_dir_prefix(cam)
print("SAM3D initialized")

for base_dir in find_extracted_dirs(ROOT_DIR):
    rgb_dir    = os.path.join(base_dir, f"{prefix}_color_images")
    depth_path = os.path.join(base_dir, f"{prefix}_depth_data", f"{prefix}_depth_data.npy")
    mask_dir   = os.path.join(base_dir, "sam3_masks")
    out_dir    = os.path.join(base_dir, f"sam3D_output_{cam}", "per_frame")

    if not os.path.isdir(rgb_dir) or not os.path.exists(depth_path):
        continue
    os.makedirs(out_dir, exist_ok=True)

    depth_all = np.load(depth_path, allow_pickle=True)
    rgb_files = sorted(f for f in os.listdir(rgb_dir) if f.endswith((".png", ".jpg", ".jpeg")))
    print(f"\n{base_dir} ({len(rgb_files)} frames)")

    for idx, fname in enumerate(rgb_files):
        out_path = os.path.join(out_dir, f"frame_{idx:06d}.npy")
        if os.path.exists(out_path) or idx < SKIP_FIRST_N:
            continue

        rgb = read_rgb(os.path.join(rgb_dir, fname), cam)
        if rgb is None:
            continue

        mask = read_mask(os.path.join(mask_dir, f"{idx:05d}_mask.png"))
        if mask is None:
            continue

        z = depth_all[idx].astype("float32") / depth_scale
        z[(~np.isfinite(z)) | (z <= 0) | (z > 3.0)] = 0.0
        if not frame_passes_quality(mask, z, MIN_MASK_PIX, MIN_DEPTH_PIX):
            continue

        result = sam3d.update(color=rgb, mask=mask, depth=depth_all[idx], depth_scale=depth_scale)
        save_frame_npy(out_path, cam, result, strip_keys=STRIP_KEYS)
        print(f"  [{idx:04d}] saved")

print("\nDone.")
