#!/usr/bin/env python3
"""
Measure the dimensions of an OBJ or PLY file along all axes and report the maximum.
"""
import sys
import numpy as np
import open3d as o3d

def measure_obj(filepath):
    """Load a mesh (.obj or .ply, ASCII or binary) and measure dimensions"""
    mesh = o3d.io.read_triangle_mesh(str(filepath))
    vertices = np.asarray(mesh.vertices)

    if len(vertices) == 0:
        print("No vertices found in mesh file!")
        return
    
    # Calculate bounding box
    min_coords = vertices.min(axis=0)
    max_coords = vertices.max(axis=0)
    
    # Calculate dimensions along each axis
    dimensions = max_coords - min_coords
    
    print(f"\n{'='*60}")
    print(f"Mesh File: {filepath}")
    print(f"{'='*60}")
    print(f"\nNumber of vertices: {len(vertices)}")
    print(f"\nBounding Box:")
    print(f"  Min: [{min_coords[0]:.6f}, {min_coords[1]:.6f}, {min_coords[2]:.6f}]")
    print(f"  Max: [{max_coords[0]:.6f}, {max_coords[1]:.6f}, {max_coords[2]:.6f}]")
    print(f"\nDimensions:")
    print(f"  X-axis: {dimensions[0]:.6f}")
    print(f"  Y-axis: {dimensions[1]:.6f}")
    print(f"  Z-axis: {dimensions[2]:.6f}")
    
    # Find maximum axis
    max_axis_idx = np.argmax(dimensions)
    axis_names = ['X', 'Y', 'Z']
    max_axis_name = axis_names[max_axis_idx]
    max_length = dimensions[max_axis_idx]
    
    print(f"\n{'='*60}")
    print(f"MAXIMUM AXIS: {max_axis_name}-axis")
    print(f"LENGTH: {max_length:.6f} units")
    print(f"{'='*60}\n")
    
    return max_length

if __name__ == "__main__":
    if len(sys.argv) > 1:
        obj_file = sys.argv[1]
    else:
        obj_file = "/mnt/disk_air_fast_2/ayad/ontouch/data/apple/apple_0/extracted_recording_1784886064/threed_object/rs_D435/mesh.ply"
    
    measure_obj(obj_file)
