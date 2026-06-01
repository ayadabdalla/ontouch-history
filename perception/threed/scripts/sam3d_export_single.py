"""
Extract and export pose + colored mesh from a single SAM3D per-frame .npy file.

Reads a {cam: sam3d_dict} .npy file, exports:
  pose.npz  — translation, rotation, scale
  mesh.ply  — vertex-colored mesh
  mesh.obj  — geometry-only (for compatibility)

Opens an Open3D viewer on the exported mesh.

Usage:
    python sam3d_export_frame.py <frame.npy> <cam> [out_dir]
"""
import os
import sys

import numpy as np
import open3d as o3d

from perception.threed.sam3d_utils import mesh_to_trimesh, to_numpy

if len(sys.argv) < 3:
    print("Usage: sam3d_export_frame.py <frame.npy> <cam> [out_dir]")
    sys.exit(1)

npy_path = sys.argv[1]
cam      = sys.argv[2]
out_dir  = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(npy_path)
os.makedirs(out_dir, exist_ok=True)

data = np.load(npy_path, allow_pickle=True).item()
sam3d_out = data[cam]
print("Keys:", list(sam3d_out.keys()))

# pose
pose_keys = ("translation", "rotation", "scale")
pose_dict = {k: to_numpy(sam3d_out[k]) for k in pose_keys if k in sam3d_out}
if pose_dict:
    np.savez_compressed(os.path.join(out_dir, "pose.npz"), **pose_dict)
    print("[saved] pose.npz")

# mesh
scale = pose_dict.get("scale")
tri = mesh_to_trimesh(sam3d_out["mesh"][0], scale=scale)
tri.export(os.path.join(out_dir, "mesh.ply"))
tri.export(os.path.join(out_dir, "mesh.obj"))
print("[saved] mesh.ply  mesh.obj")

# visualize
o3d_mesh = o3d.io.read_triangle_mesh(os.path.join(out_dir, "mesh.ply"))
o3d_mesh.compute_vertex_normals()
o3d.visualization.draw_geometries([o3d_mesh], window_name="mesh.ply", width=1280, height=720)
