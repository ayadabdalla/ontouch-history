#!/usr/bin/env python3
"""
Visualize a PLY with a coordinate triad at the origin — X red, Y green, Z blue.

Shows the geometry in the frame it is stored in, no pose applied.

Run:
    /opt/ontouch/bin/python /ontouch/visualization/scripts/visualize_ply_default_axes.py path/to/mesh.ply
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("ply", type=Path)
p.add_argument("--axis-size", type=float, default=0.0,
               help="triad length in file units (default: 0.75 * max extent)")
args = p.parse_args()

geom = o3d.io.read_triangle_mesh(str(args.ply))
if len(geom.triangles) > 0:
    geom.compute_vertex_normals()
    points = np.asarray(geom.vertices)
else:
    geom = o3d.io.read_point_cloud(str(args.ply))
    points = np.asarray(geom.points)

extent = points.max(axis=0) - points.min(axis=0)
print(f"{len(points)} points   extent {extent.round(4)}   centroid {points.mean(axis=0).round(4)}")

size = args.axis_size if args.axis_size > 0 else float(extent.max()) * 0.75
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
o3d.visualization.draw_geometries([geom, axes], window_name=args.ply.name)
