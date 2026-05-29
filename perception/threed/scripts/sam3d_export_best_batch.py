"""
Batch-export pose + mesh from the clearest-view frame of every recording.

For each recording under DATA_ROOT that has a sam3D_output_{cam}/ directory:
  1. Reads best_frames.json to find the clearest-view frame index.
  2. Extracts pose.npz, mesh.ply, mesh.obj from the matching .npy file.
  3. Copies mesh.ply and mesh.obj into a sibling sam3d_mesh/ folder.

Usage:
    python sam3d_export_best_batch.py <data_root> <cam>
"""
import os
import shutil
import sys

import numpy as np

from perception.threed.sam3d_utils import find_extracted_dirs, load_best_frame_idx, mesh_to_trimesh, to_numpy

if len(sys.argv) < 3:
    print("Usage: sam3d_export_best_batch.py <data_root> <cam>")
    sys.exit(1)

DATA_ROOT = sys.argv[1]
CAM = sys.argv[2]

processed = skipped = errors = 0

for base_dir in find_extracted_dirs(DATA_ROOT):
    sam3d_out_dir = os.path.join(base_dir, f"sam3D_output_{CAM}")
    if not os.path.isdir(sam3d_out_dir):
        continue

    frame_idx = load_best_frame_idx(base_dir, CAM)
    if frame_idx is None:
        print(f"[warn] no best_frames.json or cam entry: {base_dir}")
        continue

    per_frame_dir = os.path.join(sam3d_out_dir, "per_frame")
    npy_path = os.path.join(per_frame_dir, f"frame_{frame_idx:06d}.npy")
    if not os.path.exists(npy_path):
        print(f"[warn] .npy not found (frame {frame_idx:06d}): {base_dir}")
        continue

    label = "/".join(base_dir.split(os.sep)[-3:])
    ply_path = os.path.join(per_frame_dir, "mesh.ply")

    if not os.path.exists(ply_path):
        try:
            data = np.load(npy_path, allow_pickle=True).item()
            sam3d_out = data[CAM]
            scale = to_numpy(sam3d_out["scale"]) if "scale" in sam3d_out else None
            tri = mesh_to_trimesh(sam3d_out["mesh"][0], scale=scale)
            os.makedirs(per_frame_dir, exist_ok=True)
            tri.export(ply_path)
            tri.export(os.path.join(per_frame_dir, "mesh.obj"))
            pose_keys = ("translation", "rotation", "scale")
            pose_dict = {k: to_numpy(sam3d_out[k]) for k in pose_keys if k in sam3d_out}
            if pose_dict:
                np.savez_compressed(os.path.join(per_frame_dir, "pose.npz"), **pose_dict)
            print(f"  [extracted] {label}  frame {frame_idx:06d}")
            processed += 1
        except Exception as exc:
            print(f"  [error] {label}: {exc}")
            errors += 1
            continue
    else:
        print(f"  [skip] {label}  mesh.ply exists")
        skipped += 1

    # copy to sam3d_mesh/
    sam3d_mesh_dir = os.path.join(base_dir, "sam3d_mesh")
    try:
        os.makedirs(sam3d_mesh_dir, exist_ok=True)
        dst_obj = os.path.join(sam3d_mesh_dir, "mesh.obj")
        if os.path.exists(dst_obj) and not os.path.exists(os.path.join(sam3d_mesh_dir, "mesh_old.obj")):
            os.rename(dst_obj, os.path.join(sam3d_mesh_dir, "mesh_old.obj"))
        shutil.copy2(ply_path, os.path.join(sam3d_mesh_dir, "mesh.ply"))
        shutil.copy2(os.path.join(per_frame_dir, "mesh.obj"), dst_obj)
        print(f"  [copy] -> {sam3d_mesh_dir}")
    except Exception as exc:
        print(f"  [error] copy failed: {exc}")
        errors += 1

print(f"\nDone. extracted={processed}  skipped={skipped}  errors={errors}")
