"""
Reconstruct a static object mesh from a multi-view conical scan recording.

Input layout (produced by record_conical_scan.py):
    <scan_dir>/depth/          depth PNGs
    <scan_dir>/rgb/            colour PNGs
    <scan_dir>/sam2-vid_output/  binary masks
    <scan_dir>/metadata_*.json   robot poses

Output: reconstruction.ply (point cloud) and mesh.ply (triangle mesh).
"""
import sys

import numpy as np

from perception.threed.static_object_reconstructor import StaticObjectReconstructor

CAMERA_TRANSFORM_PATH = "/path/to/hand_T_camera.npy"   # update before running
SCAN_DIR              = "/path/to/scan_dir"             # update before running

camera_to_hand = np.load(CAMERA_TRANSFORM_PATH)

reconstructor = StaticObjectReconstructor(
    camera_to_hand_transform=camera_to_hand,
    depth_range=(0.07, 0.5),
    voxel_size=0.002,
    use_icp=False,
    icp_threshold=0.05,
)

reconstructor.load_dataset(SCAN_DIR)
center, radius = reconstructor.analyze_robot_poses()
print(f"Scan center: {center}, radius: {radius:.3f} m")

reconstructor.reconstruct(apply_filtering=True, create_mesh=False)

reconstructor.save_reconstruction("reconstruction.ply", save_mesh=False)
reconstructor.save_reconstruction("mesh.ply", save_mesh=True)

stats = reconstructor.get_reconstruction_stats()
print("\nReconstruction statistics:")
for k, v in stats.items():
    print(f"  {k}: {v}")
