#!/usr/bin/env python3
"""Numerically evaluate fixed camera->robot-base extrinsics from an extracted recording.

The companion script ``test_calibration.py`` is a *visual* check: it transforms a
point cloud into the robot base frame and asks a human to eyeball whether the
coordinate frame lands where it should. This script answers the same question
with numbers, using only data already present in an extracted recording.

Five independent tests, in increasing order of strength:

  T1  matrix sanity          - is the stored 4x4 a valid rigid transform at all?
  T2  ground plane           - does the table come out flat and level in the base
                               frame, and at what height? Run per camera, so
                               cameras also cross-check each other.
  T3  robot table reference  - where does the *robot* think the table is? Derived
                               from forward kinematics at grasp closure plus the
                               measured gripper width. Independent of every
                               camera, so it is the reference T2 is scored against.
  T4  EE-frame invariance    - the observed gripper point cluster, expressed in
                               the end-effector frame, must be the *same* cluster
                               in every frame. Its spread across poses is a
                               calibration error measure that assumes nothing
                               about gripper geometry or which point is observed.
  T5  grasped object         - fit a sphere to the segmented object while it is
                               held. Radius vs. gripper width checks depth scale;
                               centre vs. TCP checks extrinsic translation.

T3 is the only absolute ground truth here, and it costs nothing extra: the robot
tells you the height of the object's centre at the instant the fingers close, and
the gripper width tells you the object's diameter.

Usage
-----
    python -m hardware.cameras.calibration.scripts.evaluate_calibration_numeric \
        --recording /path/to/extracted_recording_XXXX

    # single camera, denser frame sampling, machine-readable output
    python -m hardware.cameras.calibration.scripts.evaluate_calibration_numeric \
        --recording <dir> --cameras orbbec --stride 5 --json report.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d

# Directory prefixes differ from the camera keys used in metadata: metadata says
# "rs_D405", the recording writes "rsD405_depth_data/". Keep the mapping explicit.
_DIR_PREFIX = {"rs_D405": "rsD405", "rs_D435": "rsD435"}

# Fallback depth scale for cameras that ship no <prefix>_depth_scale array. The
# Orbbec extractor writes raw millimetres.
_DEFAULT_DEPTH_SCALE = 1e-3

_MM = 1000.0


def dir_prefix(camera: str) -> str:
    return _DIR_PREFIX.get(camera, camera)


# --------------------------------------------------------------------------- #
# recording access
# --------------------------------------------------------------------------- #
class Recording:
    """Lazy accessor for the parts of an extracted recording this script needs."""

    def __init__(self, root: Path):
        self.root = Path(root)
        meta = np.load(self.root / "metadata" / "metadata.npy", allow_pickle=True).item()
        self.meta = meta
        self.extrinsics: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=float) for k, v in meta["camera_extrinsics"].items()
        }
        self.intrinsics: Dict[str, dict] = meta["config"]["CAMERA_INTRINSICS"]
        self.extrinsics_paths: Dict[str, str] = meta["config"].get("CAMERA_EXTRINSICS_PATHS", {})
        self.ee_poses = np.load(self.root / "robot_poses" / "robot_poses.npy")
        self.gripper_widths = np.load(self.root / "gripper_widths" / "gripper_widths.npy")
        self.n_frames = len(self.ee_poses)
        self._depth: Dict[str, np.ndarray] = {}
        self._scale: Dict[str, np.ndarray] = {}
        self._grid: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def has_camera(self, camera: str) -> bool:
        p = dir_prefix(camera)
        return (self.root / f"{p}_depth_data" / f"{p}_depth_data.npy").exists()

    def depth_stack(self, camera: str) -> np.ndarray:
        if camera not in self._depth:
            p = dir_prefix(camera)
            self._depth[camera] = np.load(
                self.root / f"{p}_depth_data" / f"{p}_depth_data.npy", mmap_mode="r"
            )
        return self._depth[camera]

    def depth_scale(self, camera: str, frame: int) -> float:
        if camera not in self._scale:
            p = dir_prefix(camera)
            f = self.root / f"{p}_depth_scale" / f"{p}_depth_scale.npy"
            self._scale[camera] = np.ravel(np.load(f, allow_pickle=True)) if f.exists() else None
        s = self._scale[camera]
        if s is None:
            return _DEFAULT_DEPTH_SCALE
        v = float(s[min(frame, len(s) - 1)])
        # Recordings disagree on the convention: some store metres-per-unit
        # (1e-4), others units-per-metre (10000). No real depth camera has a
        # metres-per-unit scale above 1, so the large value is the reciprocal.
        return 1.0 / v if v > 1.0 else v

    def _pixel_grid(self, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        if shape not in self._grid:
            h, w = shape
            self._grid[shape] = np.meshgrid(np.arange(w), np.arange(h))
        return self._grid[shape]

    def mask(self, camera: str, frame: int) -> Optional[np.ndarray]:
        f = self.root / "segmentation_masks" / "sam3_output" / camera / f"{frame:05d}_mask.png"
        if not f.exists():
            return None
        m = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        return None if m is None else m > 0

    def cloud_base(
        self,
        camera: str,
        frame: int,
        mask: Optional[np.ndarray] = None,
        z_range: Tuple[float, float] = (0.2, 4.0),
    ) -> np.ndarray:
        """Back-project one depth frame and express it in the robot base frame."""
        z = np.asarray(self.depth_stack(camera)[frame]).astype(np.float32)
        z = z * self.depth_scale(camera, frame)
        u, v = self._pixel_grid(z.shape)
        ok = (z > z_range[0]) & (z < z_range[1])
        if mask is not None:
            ok &= mask
        if not ok.any():
            return np.empty((0, 3))
        K = self.intrinsics[camera]
        zz = z[ok]
        pts = np.stack(
            [(u[ok] - K["cx"]) * zz / K["fx"], (v[ok] - K["cy"]) * zz / K["fy"], zz], axis=1
        )
        T = self.extrinsics[camera]
        return pts @ T[:3, :3].T + T[:3, 3]


# --------------------------------------------------------------------------- #
# T1 - matrix sanity
# --------------------------------------------------------------------------- #
def test_matrix_sanity(T: np.ndarray) -> dict:
    R = T[:3, :3]
    orth = float(np.abs(R.T @ R - np.eye(3)).max())
    det = float(np.linalg.det(R))
    axis = R[:, 2]
    return {
        "orthonormality_error": orth,
        "determinant": det,
        "camera_position_mm": (T[:3, 3] * _MM).tolist(),
        "optical_axis_in_base": axis.tolist(),
        "optical_axis_tilt_from_base_minus_z_deg": float(
            np.degrees(np.arccos(np.clip(-axis[2], -1, 1)))
        ),
        "bottom_row_ok": bool(np.allclose(T[3], [0, 0, 0, 1])),
        "passed": bool(orth < 1e-6 and abs(det - 1) < 1e-6 and np.allclose(T[3], [0, 0, 0, 1])),
    }


# --------------------------------------------------------------------------- #
# T2 - ground plane
# --------------------------------------------------------------------------- #
def _fit_planes(
    pcd: o3d.geometry.PointCloud, n_planes: int, thresh: float
) -> List[Tuple[np.ndarray, int, float]]:
    """Sequential RANSAC. Returns (plane_coeffs, n_inliers, inlier_rms) per plane."""
    out = []
    rest = pcd
    for _ in range(n_planes):
        if len(rest.points) < 200:
            break
        coeffs, idx = rest.segment_plane(thresh, 3, 2000)
        coeffs = np.asarray(coeffs, dtype=float)
        if coeffs[2] < 0:  # canonical: normal points along +z of the base frame
            coeffs = -coeffs
        pts = np.asarray(rest.points)[idx]
        rms = float(np.sqrt((((pts @ coeffs[:3]) + coeffs[3]) ** 2).mean()))
        out.append((coeffs, len(idx), rms))
        rest = rest.select_by_index(idx, invert=True)
    return out


def test_ground_plane(
    rec: Recording,
    camera: str,
    frames: List[int],
    roi_xy: float = 0.6,
    roi_z: Tuple[float, float] = (-0.35, 0.25),
    voxel: float = 0.004,
    thresh: float = 0.005,
    max_tilt_deg: float = 35.0,
) -> dict:
    """Fit the table plane in the base frame and report its tilt and height.

    A correct calibration puts the table normal along the base +z axis (tilt ~0)
    and its height wherever the table physically is. The dominant plane in view is
    not always the table (a back wall can win), so candidate planes are gated on
    being roughly horizontal in the base frame; ``max_tilt_deg`` is deliberately
    generous so that a genuinely mis-calibrated camera is still scored rather than
    silently skipped.
    """
    pts = []
    for f in frames:
        c = rec.cloud_base(camera, f)
        if len(c):
            sel = (
                (np.abs(c[:, 0] - 0.5) < roi_xy)
                & (np.abs(c[:, 1]) < roi_xy)
                & (c[:, 2] > roi_z[0])
                & (c[:, 2] < roi_z[1])
            )
            pts.append(c[sel])
    if not pts:
        return {"error": "no points in workspace ROI"}
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(pts)))
    pcd = pcd.voxel_down_sample(voxel)
    n_total = len(pcd.points)
    if n_total < 500:
        return {"error": f"only {n_total} points in workspace ROI"}

    planes = _fit_planes(pcd, 8, thresh)
    if not planes:
        return {"error": "no plane found"}

    def describe(coeffs, n_in, rms):
        n = coeffs[:3]
        return {
            "tilt_from_base_z_deg": float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1)))),
            "height_at_base_origin_mm": float(-coeffs[3] / n[2] * _MM),
            "normal": n.tolist(),
            "inliers": int(n_in),
            "inlier_rms_mm": rms * _MM,
        }

    horizontal = [p for p in planes if np.degrees(np.arccos(min(1.0, abs(p[0][2])))) < max_tilt_deg]
    best = max(horizontal, key=lambda p: p[1]) if horizontal else None
    return {
        "points_used": n_total,
        "dominant_plane": describe(*max(planes, key=lambda p: p[1])),
        "table_plane": describe(*best) if best else None,
        "table_is_dominant": bool(best is not None and best[1] == max(planes, key=lambda p: p[1])[1]),
    }


# --------------------------------------------------------------------------- #
# T3 - robot-derived table height (camera independent)
# --------------------------------------------------------------------------- #
def test_robot_table_reference(
    rec: Recording, open_closed_split: Optional[float] = None, object_radius: Optional[float] = None
) -> dict:
    """Recover the table height from robot kinematics alone.

    At the instant the fingers close on an object that is still resting on the
    table, the TCP sits at the object's centre height and the gripper width equals
    the object's grasped diameter, so ``table_z = z_tcp - width/2``. This uses no
    camera at all, which is exactly what makes it a usable reference for T2.

    Assumes a roughly spherical object grasped near its equator. Pass
    ``object_radius`` to override the width-derived radius for other shapes.
    """
    w = rec.gripper_widths
    z = rec.ee_poses[:, 2, 3]
    if open_closed_split is None:
        # Gripper width is strongly bimodal (open vs. closed on the object);
        # split halfway between the two modes.
        open_closed_split = 0.5 * (np.percentile(w, 5) + np.percentile(w, 95))
    closed = w < open_closed_split
    starts = np.where(np.diff(closed.astype(int)) == 1)[0] + 1
    ends = np.where(np.diff(closed.astype(int)) == -1)[0] + 1
    if len(starts) == 0:
        return {"error": "no grasp closure detected", "width_split_m": float(open_closed_split)}
    if len(ends) < len(starts):
        ends = np.append(ends, len(closed))

    events = []
    for s, e in zip(starts, ends):
        seg = slice(s, e)
        r = object_radius if object_radius is not None else float(w[seg].mean()) / 2.0
        # Require an actual lift, otherwise "closed" may just be an idle re-grip.
        lift = float(z[seg].max() - z[s])
        events.append(
            {
                "close_frame": int(s),
                "release_frame": int(e),
                "tcp_z_at_close_mm": float(z[s] * _MM),
                "grasp_width_mm": float(w[seg].mean() * _MM),
                "object_radius_mm": r * _MM,
                "table_z_mm": float((z[s] - r) * _MM),
                "lift_height_mm": lift * _MM,
            }
        )
    lifted = [e for e in events if e["lift_height_mm"] > 50.0]
    used = lifted or events
    heights = np.array([e["table_z_mm"] for e in used])
    radii = np.array([e["object_radius_mm"] for e in used])
    return {
        "width_split_m": float(open_closed_split),
        "events": events,
        "n_events_used": len(used),
        "table_z_mm": float(heights.mean()),
        "table_z_spread_mm": float(heights.std()),
        "object_radius_mm": float(radii.mean()),
    }


# --------------------------------------------------------------------------- #
# T4 - EE-frame invariance of the observed gripper
# --------------------------------------------------------------------------- #
def test_ee_frame_invariance(
    rec: Recording,
    camera: str,
    frames: List[int],
    min_ee_height: float = 0.22,
    box_xy: float = 0.09,
    box_z: Tuple[float, float] = (-0.16, 0.10),
    min_points: int = 300,
) -> dict:
    """Measure how much the observed gripper 'moves' in the end-effector frame.

    The gripper is rigidly attached to the end effector, so whatever point of it a
    given crop-and-median picks out, that point has *fixed* EE-frame coordinates.
    Re-expressing it via a correct extrinsic therefore yields the same coordinates
    in every frame; any spread is calibration error. This needs no gripper model
    and no knowledge of which physical point is being measured.

    Caveat: self-occlusion changes with viewing angle, so a few mm of spread is
    expected even for a perfect calibration. Treat the result as a floor on the
    error, not an exact figure.
    """
    obs = []
    for f in frames:
        E = rec.ee_poses[f]
        if E[2, 3] < min_ee_height:  # keep the gripper clear of the table
            continue
        c = rec.cloud_base(camera, f)
        if not len(c):
            continue
        c = c[c[:, 2] > E[2, 3] - 0.12]
        if not len(c):
            continue
        pe = (c - E[:3, 3]) @ E[:3, :3]  # base -> EE frame
        box = (
            (np.abs(pe[:, 0]) < box_xy)
            & (np.abs(pe[:, 1]) < box_xy)
            & (pe[:, 2] > box_z[0])
            & (pe[:, 2] < box_z[1])
        )
        if box.sum() < min_points:
            continue
        obs.append((f, np.median(pe[box], axis=0)))
    if len(obs) < 5:
        return {"error": f"only {len(obs)} usable frames"}
    C = np.array([o[1] for o in obs])
    std = C.std(axis=0)
    return {
        "n_frames": len(obs),
        "mean_ee_frame_mm": (C.mean(axis=0) * _MM).tolist(),
        "std_ee_frame_mm": (std * _MM).tolist(),
        "spread_rms_mm": float(np.sqrt((std**2).sum()) * _MM),
        "peak_to_peak_mm": (np.ptp(C, axis=0) * _MM).tolist(),
    }


# --------------------------------------------------------------------------- #
# T5 - grasped object
# --------------------------------------------------------------------------- #
def _fit_sphere(P: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    A = np.hstack([2 * P, np.ones((len(P), 1))])
    sol, *_ = np.linalg.lstsq(A, (P**2).sum(axis=1), rcond=None)
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 0.0)))
    return c, r, np.abs(np.linalg.norm(P - c, axis=1) - r)


def test_grasped_object(
    rec: Recording,
    camera: str,
    frames: List[int],
    radius_range: Tuple[float, float] = (0.02, 0.06),
    min_ee_height: float = 0.10,
    max_tcp_distance: float = 0.09,
    min_points: int = 300,
) -> dict:
    """Sphere-fit the segmented object while it is held, and compare to the TCP.

    Two separate signals fall out. The fitted radius against half the gripper
    width is a *depth scale* check that does not involve the extrinsics at all --
    if those agree, a table-height discrepancy cannot be blamed on depth scaling.
    The centre expressed in the EE frame is a *translation* check: while the object
    is gripped it is rigidly attached to the end effector, so that offset must be
    both small and constant.
    """
    recs = []
    for f in frames:
        m = rec.mask(camera, f)
        if m is None or m.sum() < 400:
            continue
        P = rec.cloud_base(camera, f, mask=m)
        if len(P) < min_points:
            continue
        c, r, err = _fit_sphere(P)
        for _ in range(3):  # robust reweight against mask bleed onto table/gripper
            keep = err < max(0.006, np.percentile(err, 80))
            if keep.sum() < min_points:
                break
            c, r, _ = _fit_sphere(P[keep])
            err = np.abs(np.linalg.norm(P - c, axis=1) - r)
        if not radius_range[0] < r < radius_range[1]:
            continue
        E = rec.ee_poses[f]
        ce = E[:3, :3].T @ (c - E[:3, 3])
        recs.append(
            {
                "frame": f,
                "radius": r,
                "centre_ee": ce,
                "tcp_distance": float(np.linalg.norm(ce)),
                "ee_height": float(E[2, 3]),
                "width": float(rec.gripper_widths[f]),
                "fit_rms": float(np.sqrt((err[err < np.percentile(err, 80)] ** 2).mean())),
            }
        )
    if not recs:
        return {"error": "no valid sphere fits"}
    held = [
        r for r in recs if r["tcp_distance"] < max_tcp_distance and r["ee_height"] > min_ee_height
    ]
    out = {
        "n_fits": len(recs),
        "radius_mm": float(np.median([r["radius"] for r in recs]) * _MM),
        "radius_std_mm": float(np.std([r["radius"] for r in recs]) * _MM),
        "fit_rms_mm": float(np.median([r["fit_rms"] for r in recs]) * _MM),
        "n_held_frames": len(held),
    }
    if held:
        C = np.array([r["centre_ee"] for r in held])
        wid = np.array([r["width"] for r in held])
        held_radius = float(np.mean([r["radius"] for r in held]))
        out.update(
            {
                "centre_in_ee_frame_mm": (C.mean(axis=0) * _MM).tolist(),
                "centre_spread_rms_mm": float(np.sqrt((C.std(axis=0) ** 2).sum()) * _MM),
                "tcp_offset_mm": float(np.linalg.norm(C.mean(axis=0)) * _MM),
                "held_radius_mm": held_radius * _MM,
                "gripper_half_width_mm": float(wid.mean() / 2 * _MM),
                "radius_minus_half_width_mm": float(held_radius - wid.mean() / 2) * _MM,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _fmt(x, p=1):
    return "n/a" if x is None else f"{x:.{p}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", required=True, type=Path, help="extracted_recording_* directory")
    ap.add_argument("--cameras", nargs="*", default=None, help="default: all cameras in metadata")
    ap.add_argument("--stride", type=int, default=15, help="frame sampling stride")
    ap.add_argument("--plane-frames", type=int, default=3, help="frames aggregated for the plane fit")
    ap.add_argument("--object-radius", type=float, default=None, help="override [m] for T3")
    ap.add_argument("--json", type=Path, default=None, help="write the full report as JSON")
    args = ap.parse_args()

    rec = Recording(args.recording)
    cameras = args.cameras or list(rec.extrinsics)
    cameras = [c for c in cameras if rec.has_camera(c)]
    frames = list(range(0, rec.n_frames, args.stride))
    plane_frames = frames[:: max(1, len(frames) // args.plane_frames)][: args.plane_frames]

    print("=" * 78)
    print(f"Calibration evaluation: {args.recording}")
    print(f"{rec.n_frames} frames | cameras: {', '.join(cameras)} | sampling every {args.stride}")
    print("=" * 78)

    report = {"recording": str(args.recording), "cameras": {}}

    print("\n[T3] Robot-derived table height (camera independent -- reference)")
    t3 = test_robot_table_reference(rec, object_radius=args.object_radius)
    report["robot_table_reference"] = t3
    if "error" in t3:
        print(f"  {t3['error']}")
        ref_z = None
    else:
        ref_z = t3["table_z_mm"]
        for e in t3["events"]:
            print(
                f"  grasp @ frame {e['close_frame']:5d}: TCP z={e['tcp_z_at_close_mm']:7.1f} mm  "
                f"width={e['grasp_width_mm']:5.1f} mm  lift={e['lift_height_mm']:6.1f} mm  "
                f"-> table z={e['table_z_mm']:+7.1f} mm"
            )
        print(
            f"  => table z = {ref_z:+.1f} mm (spread {t3['table_z_spread_mm']:.1f} mm over "
            f"{t3['n_events_used']} grasps), object radius {t3['object_radius_mm']:.1f} mm"
        )

    for cam in cameras:
        T = rec.extrinsics[cam]
        print(f"\n{'-' * 78}\nCamera: {cam}")
        src = rec.extrinsics_paths.get(cam)
        if src:
            print(f"  extrinsics source: {src}")
        cr = {"extrinsics_source": src}

        t1 = test_matrix_sanity(T)
        cr["matrix_sanity"] = t1
        pos = t1["camera_position_mm"]
        print(f"\n  [T1] matrix sanity: {'PASS' if t1['passed'] else 'FAIL'}  "
              f"(orthonormality {t1['orthonormality_error']:.2e}, det {t1['determinant']:.9f})")
        print(f"       camera at [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm, optical axis "
              f"{t1['optical_axis_tilt_from_base_minus_z_deg']:.1f} deg off base -Z")

        t2 = test_ground_plane(rec, cam, plane_frames)
        cr["ground_plane"] = t2
        print("\n  [T2] ground plane in base frame")
        if "error" in t2:
            print(f"       {t2['error']}")
        else:
            tp = t2["table_plane"]
            if tp is None:
                dp = t2["dominant_plane"]
                print(f"       no near-horizontal plane found; dominant plane tilt "
                      f"{dp['tilt_from_base_z_deg']:.2f} deg -- extrinsics likely far off")
            else:
                print(f"       tilt from base XY plane : {tp['tilt_from_base_z_deg']:.2f} deg "
                      f"(0 = table parallel to robot base)")
                print(f"       height at base origin   : {tp['height_at_base_origin_mm']:+.1f} mm "
                      f"({tp['inliers']} inliers, plane rms {tp['inlier_rms_mm']:.1f} mm)")
                if ref_z is not None:
                    err = tp["height_at_base_origin_mm"] - ref_z
                    cr["table_height_error_vs_robot_mm"] = err
                    print(f"       error vs. robot (T3)    : {err:+.1f} mm")
                if not t2["table_is_dominant"]:
                    print("       note: the table was not the largest plane in view")

        t4 = test_ee_frame_invariance(rec, cam, frames)
        cr["ee_frame_invariance"] = t4
        print("\n  [T4] gripper consistency in the EE frame")
        if "error" in t4:
            print(f"       {t4['error']}")
        else:
            print(f"       observed point spread   : {t4['spread_rms_mm']:.1f} mm rms over "
                  f"{t4['n_frames']} poses  (perfect calibration -> a few mm)")
            print(f"       per-axis std            : "
                  f"[{', '.join(f'{v:.1f}' for v in t4['std_ee_frame_mm'])}] mm")

        t5 = test_grasped_object(rec, cam, frames)
        cr["grasped_object"] = t5
        print("\n  [T5] grasped object")
        if "error" in t5:
            print(f"       {t5['error']}")
        else:
            print(f"       sphere radius           : {t5['radius_mm']:.1f} mm "
                  f"(+/-{t5['radius_std_mm']:.1f}, fit rms {t5['fit_rms_mm']:.1f} mm) "
                  f"over {t5['n_fits']} frames")
            if "tcp_offset_mm" in t5:
                c = t5["centre_in_ee_frame_mm"]
                print(f"       held radius - half width: {t5['held_radius_mm']:.1f} - "
                      f"{t5['gripper_half_width_mm']:.1f} = "
                      f"{t5['radius_minus_half_width_mm']:+.1f} mm  (depth scale check)")
                print(f"       centre offset from TCP  : {t5['tcp_offset_mm']:.1f} mm at "
                      f"[{c[0]:+.1f}, {c[1]:+.1f}, {c[2]:+.1f}] EE frame, spread "
                      f"{t5['centre_spread_rms_mm']:.1f} mm ({t5['n_held_frames']} held frames)")

        report["cameras"][cam] = cr

    # cross-camera agreement on the table falls out of T2 for free
    heights = {
        c: r["ground_plane"]["table_plane"]["height_at_base_origin_mm"]
        for c, r in report["cameras"].items()
        if r.get("ground_plane", {}).get("table_plane")
    }
    if len(heights) > 1:
        print(f"\n{'-' * 78}\nCross-camera table height (mm at base origin)")
        for c, h in heights.items():
            tag = f"   error vs robot {h - ref_z:+7.1f} mm" if ref_z is not None else ""
            print(f"  {c:10s} {h:+8.1f}{tag}")
        if ref_z is not None:
            print(f"  {'robot (T3)':10s} {ref_z:+8.1f}   <- reference")
        print(f"  max camera-to-camera disagreement: "
              f"{max(heights.values()) - min(heights.values()):.1f} mm")
        report["cross_camera_table_height_mm"] = heights

    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=float))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
