"""Hand-aligned reference pose for the offline pose trackers.

The trackers constrain how fast a grasped object may rotate, which keeps the pose
chain continuous but says nothing about whether it starts in the right place: the
chain inherits whatever rotation ICP happened to hold at first contact, and on a
near-symmetric object that rotation is close to arbitrary. This module lets a
human fix the anchor by hand, once per recording, at the frame where the gels
first report contact.

Workflow
--------
1. The tracker writes the two clouds it is about to align -- ``cad.ply`` (mesh
   samples, scale-corrected, centred) and ``obs.ply`` (the masked depth cloud,
   centred) -- both with colours, since colour is what makes a strawberry
   alignable by eye at all.
2. CloudCompare opens on those two files. Rotate the CAD onto the observation by
   dragging, then save the CAD entity as ``cad_aligned.ply`` in the same folder
   and close the window.
3. The rotation is recovered by comparing ``cad.ply`` to ``cad_aligned.ply``.

Why recovery rather than reading a matrix out of the tool: PLY preserves vertex
order, so vertex *i* in the aligned file is vertex *i* in the original. That makes
the rotation a closed-form SVD fit with known correspondences -- no picking, no
matching, and nothing that depends on CloudCompare's console output or export
format. Any tool that can rotate a cloud and save a PLY works the same way
(MeshLab, Blender); CloudCompare is just the default.

Translation is deliberately discarded. Both clouds are centred, the trackers take
the object's position from the observation centroid, and CloudCompare may apply a
global shift on load -- so only the rotation is read back, and only the rotation
is ever stored.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d

CAD_NAME = "cad.ply"
OBS_NAME = "obs.ply"
ALIGNED_NAME = "cad_aligned.ply"
POSE_NAME = "manual_reference_pose.json"


def write_alignment_pair(out_dir: Path,
                         cad_scaled_centred: o3d.geometry.PointCloud,
                         obs_centred: o3d.geometry.PointCloud) -> "tuple[Path, Path]":
    """Write the two clouds to align. Returns (cad_path, obs_path).

    These must be the *same* clouds the tracker aligns -- the scale-corrected CAD
    and the observation after masking, outlier removal and clustering -- or the
    rotation you set by hand is not the rotation the tracker will use.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cad_path, obs_path = out_dir / CAD_NAME, out_dir / OBS_NAME
    aligned = out_dir / ALIGNED_NAME
    if aligned.exists():
        # A leftover from an earlier attempt would be read back as this run's
        # answer without the user touching anything.
        aligned.unlink()
    o3d.io.write_point_cloud(str(cad_path), cad_scaled_centred)
    o3d.io.write_point_cloud(str(obs_path), obs_centred)
    return cad_path, obs_path


def external_tool_env() -> dict:
    """This process's environment with its Qt overrides removed.

    ``import cv2`` sets ``QT_QPA_PLATFORM_PLUGIN_PATH`` and ``QT_QPA_FONTDIR`` to
    OpenCV's own bundled Qt5. A subprocess inherits them, so a system Qt
    application loads OpenCV's plugins against a different Qt build and aborts
    with "Could not load the Qt platform plugin xcb" before drawing anything.
    Only variables pointing inside the virtualenv are dropped, so a deliberate
    setting such as ``QT_QPA_PLATFORM=xcb`` still applies.
    """
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("QT_")]:
        if "site-packages" in env[key]:
            env.pop(key)
    return env


def launch_cloudcompare(cad_path: Path, obs_path: Path,
                        binary: str = "CloudCompare",
                        timeout_s: "float | None" = None) -> bool:
    """Open both clouds in CloudCompare and block until the window closes.

    Returns False when the binary is not on PATH, which is the normal case inside
    the dev container -- the caller then falls back to waiting for the file, so
    the alignment can be done on another machine over the shared drive.
    """
    exe = shutil.which(binary)
    if exe is None:
        return False
    subprocess.run([exe, str(cad_path), str(obs_path)], timeout=timeout_s,
                   check=False, env=external_tool_env())
    return True


def wait_for_aligned(aligned_path: Path, poll_s: float = 2.0,
                     timeout_s: "float | None" = None) -> bool:
    """Block until the aligned file appears. Returns False on timeout."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while not aligned_path.exists():
        if deadline is not None and time.monotonic() > deadline:
            return False
        time.sleep(poll_s)
    # A file that is still being written reads back short or empty.
    size = -1
    while size != aligned_path.stat().st_size:
        size = aligned_path.stat().st_size
        time.sleep(0.5)
    return True


def recover_rotation(cad_path: Path, aligned_path: Path,
                     max_residual_m: float = 1e-4) -> np.ndarray:
    """Rotation taking the CAD cloud onto its hand-aligned copy.

    Correspondences are by index -- PLY keeps vertex order -- so this is Kabsch
    with the matching already known. Every way the round trip can go wrong is
    checked rather than absorbed into the fit:

    * a different point count means the tool decimated or resampled;
    * ``det < 0`` means it mirrored, and forcing det=+1 (the usual Kabsch
      reflection fix) would quietly return a plausible but wrong rotation;
    * a size change means it scaled;
    * a residual above ``max_residual_m`` means whatever was applied was not a
      rigid transform, so no single rotation describes it.

    Raises ValueError on each, since a wrong anchor here silently misorients
    every frame after first contact.
    """
    src = np.asarray(o3d.io.read_point_cloud(str(cad_path)).points, dtype=np.float64)
    dst = np.asarray(o3d.io.read_point_cloud(str(aligned_path)).points, dtype=np.float64)
    if len(src) == 0:
        raise ValueError(f"{cad_path} holds no points")
    if len(src) != len(dst):
        raise ValueError(
            f"point count changed: {len(src)} in {cad_path.name}, {len(dst)} in "
            f"{aligned_path.name}. Save the aligned CAD without decimating or "
            f"subsampling it."
        )

    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)

    src_size = float(np.sqrt((src_c ** 2).sum(axis=1).mean()))
    dst_size = float(np.sqrt((dst_c ** 2).sum(axis=1).mean()))
    if src_size < 1e-9:
        raise ValueError(f"{cad_path} is degenerate (all points coincide)")
    if abs(dst_size / src_size - 1.0) > 1e-3:
        raise ValueError(
            f"the aligned cloud is scaled by {dst_size / src_size:.4f}x. Rotate "
            f"only -- the tracker takes the object's size from its own scale "
            f"estimate, and a scaled anchor cannot be expressed as a rotation."
        )

    U, _S, Vt = np.linalg.svd(src_c.T @ dst_c)
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        raise ValueError(
            f"{aligned_path.name} is mirrored relative to {cad_path.name} "
            f"(det < 0). Check for a negative scale or a flip in the tool."
        )

    residual = np.linalg.norm(dst_c - src_c @ R.T, axis=1)
    if float(residual.max()) > max_residual_m:
        raise ValueError(
            f"no rigid rotation explains the aligned cloud: max per-point "
            f"residual {1e3 * residual.max():.3f} mm (rms "
            f"{1e3 * float(np.sqrt((residual ** 2).mean())):.3f} mm). The tool "
            f"applied something other than a rotation and translation."
        )
    return R


def rotation_is_identity(R: np.ndarray, tol_deg: float = 0.5) -> bool:
    """True when nothing was actually rotated -- usually a forgotten save."""
    cos = (float(np.trace(R)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))) < tol_deg


def save_manual_pose(path: Path, R: np.ndarray, *, frame_idx: int, camera: str,
                     mesh_path: str, pca_scale: float,
                     fitness: Optional[float] = None,
                     rmse: Optional[float] = None) -> None:
    """Store the anchor next to the recording so a re-run does not re-prompt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "R_cad_to_obs": np.asarray(R, dtype=float).tolist(),
        "frame_idx": int(frame_idx),
        "camera": str(camera),
        # The rotation is only meaningful against the mesh it was aligned with;
        # regenerating the mesh must invalidate it rather than silently reuse it.
        "mesh_path": str(mesh_path),
        "pca_scale": float(pca_scale),
        "fitness": None if fitness is None else float(fitness),
        "rmse": None if rmse is None else float(rmse),
    }
    path.write_text(json.dumps(payload, indent=2))


def load_manual_pose(path: Path, *, camera: str, mesh_path: str) -> "tuple[np.ndarray, int] | None":
    """(R, frame_idx) from a saved anchor, or None if absent or stale."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if payload.get("camera") != str(camera):
        return None
    if payload.get("mesh_path") != str(mesh_path):
        print(f"    [WARN] ignoring {path.name}: aligned against "
              f"{payload.get('mesh_path')}, now tracking against {mesh_path}")
        return None
    return np.asarray(payload["R_cad_to_obs"], dtype=float), int(payload["frame_idx"])
