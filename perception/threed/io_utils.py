"""Shared I/O helpers for offline object-pose tracking over extracted recordings.

Extracted from threed_icp_track_object_offline.py so that multiple offline
trackers (ICP, FoundationPose) can share the recording-layout contract:
depth/color/mask discovery, per-recording metadata, and the
threed_object/threed_object.npy writer consumed by the D2T render path.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
from omegaconf import OmegaConf

from perception.base import ObjectPoseResult


def _install_numpy2_pickle_compat() -> None:
    """Allow unpickling object arrays saved under numpy>=2 on a numpy 1.x runtime.

    numpy 2 renamed numpy.core -> numpy._core; pickles reference the new module
    paths. Some recordings' segmentation_masks.npy were written under numpy 2,
    so alias the old names to keep them loadable here.
    """
    if np.__version__.startswith("1.") and "numpy._core" not in sys.modules:
        import numpy.core as _core
        sys.modules["numpy._core"] = _core
        for sub in ("multiarray", "umath", "numeric", "_multiarray_umath"):
            mod = getattr(_core, sub, None)
            if mod is not None:
                sys.modules[f"numpy._core.{sub}"] = mod


_install_numpy2_pickle_compat()


def _natural_sort_key(p: Path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


def get_file_index(p: Path) -> int:
    """Extract the first integer found in the filename stem."""
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else -1


def load_image_folder(directory, extensions=(".png", ".jpg", ".tiff", ".tif")):
    """Return depth frames from a directory.

    If the directory contains exactly one .npy file, load it as an ndarray of
    shape (N, H, W).  Otherwise return a naturally-sorted list of image Paths.
    """
    d = Path(directory)
    npy_files = [f for f in d.iterdir() if f.suffix.lower() == ".npy"]
    if len(npy_files) == 1:
        return np.load(str(npy_files[0]), mmap_mode='r')
    files = [f for f in d.iterdir() if f.suffix.lower() in extensions]
    return sorted(files, key=_natural_sort_key)


def load_masks_npy(npy_path: Path, cam_name: str) -> "dict[int, np.ndarray]":
    """Load per-frame masks for one camera from a multi-camera segmentation_masks.npy.

    The file is List[Dict[cam_name, np.ndarray]] (one dict per recording frame).
    Returns {frame_idx: mask_array} for frames where cam_name is present.
    """
    data = np.load(str(npy_path), allow_pickle=True)
    return {i: d[cam_name] for i, d in enumerate(data)
            if isinstance(d, dict) and d.get(cam_name) is not None}


# Fallback valid-depth range in metres when the config carries none for a
# camera.  The lower bound reproduces the historical `depth > 0` check; the
# upper bound is open.
DEFAULT_DEPTH_RANGE_M = (0.0, float("inf"))


def depth_to_pcd(depth: np.ndarray, mask: np.ndarray,
                 intrinsics: dict, depth_scale: float, min_points: int,
                 rgb: np.ndarray | None = None,
                 depth_range_m: "tuple[float, float]" = DEFAULT_DEPTH_RANGE_M):
    """Back-project masked depth to an Open3D PointCloud in camera frame.

    depth_range_m is (min, max) in METRES — pixels whose metric depth falls
    outside are dropped along with the mask.  Use get_depth_range() to read the
    per-camera range from the tracking config.  The bounds are converted to raw
    depth units here (rather than converting the whole frame to metres) so the
    comparison stays in the source dtype.

    If rgb (H×W×3 uint8) is provided, attaches per-point colors [0,1].
    Returns (pcd, centroid) or (None, None) if too few valid points.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]

    lo_m, hi_m = depth_range_m
    lo_raw = float(lo_m) / depth_scale
    hi_raw = float(hi_m) / depth_scale if np.isfinite(hi_m) else np.inf
    valid = (mask > 0) & (depth > lo_raw) & (depth < hi_raw)

    vs, us = np.where(valid)
    if len(vs) < min_points:
        return None, None

    z = depth[vs, us].astype(np.float64) * depth_scale
    x = (us - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (vs - intrinsics["cy"]) * z / intrinsics["fy"]

    pts = np.stack([x, y, z], axis=1)
    centroid = pts.mean(axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if rgb is not None:
        colors = rgb[vs, us].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd, centroid


# ---------------------------------------------------------------------------
# Per-recording metadata helpers
# ---------------------------------------------------------------------------

def load_recording_metadata(recording_dir: Path) -> dict:
    """Load metadata/metadata.npy; return dict (empty if file missing)."""
    meta_path = recording_dir / "metadata" / "metadata.npy"
    if meta_path.exists():
        return np.load(str(meta_path), allow_pickle=True).item()
    return {}


def load_best_frames(recording_dir: Path) -> dict:
    """Load threed_object/best_frames.json; return dict (empty if file missing)."""
    p = recording_dir / "threed_object" / "best_frames.json"
    if p.exists():
        with open(p) as fh:
            return json.load(fh)
    return {}


def get_cameras(meta: dict, cfg) -> list:
    """Return the list of camera names to process for this recording."""
    if cfg.cameras is not None:
        return list(cfg.cameras)
    cameras = meta.get("cameras_used", [])
    if not cameras:
        raise ValueError(
            "No cameras found in metadata and cfg.cameras is null. "
            "Set cfg.cameras explicitly."
        )
    return list(cameras)


def _cfg_mapping(cfg, key: str) -> dict:
    """Read an optional mapping from cfg as a plain dict, tolerating an absent key.

    cfg.get(key, {}) hands back the *plain* {} default when the key is missing, and
    OmegaConf.to_container rejects anything that isn't an OmegaConf node — so the
    obvious one-liner raises ValueError precisely when the key is optional. Resolve
    only when there is a real node; an absent key or an explicit null yields {}.
    """
    node = cfg.get(key, None)
    return OmegaConf.to_container(node, resolve=True) if node is not None else {}


def get_cam2robot(meta: dict, cam_name: str, cfg) -> np.ndarray:
    """Return cam→robot 4×4, or raise if none can be resolved.

    Raises rather than returning None because the alternative is a batch run that
    completes and writes camera-frame-only output behind a single warning line —
    the poses look fine until something downstream expects the robot frame.
    """
    # 'camera_extrinsics' is the key the interactive collection script actually writes
    # (robot_3d_interactive_control_cv2.py, metadata dump), and it holds cam→robot: the
    # same script consumes it as `cam2robot` and applies it as R @ p_cam + t to reach the
    # robot frame. 'camera_to_robot_extrinsics' is checked first for any writer using the
    # explicit name. Reading only the latter silently yielded camera-frame-only output.
    for key in ("camera_to_robot_extrinsics", "camera_extrinsics"):
        extrinsics = meta.get(key) or {}
        if cam_name in extrinsics:
            T = np.array(extrinsics[cam_name])
            assert T.shape == (4, 4), f"cam2robot for {cam_name} must be 4×4"
            if np.allclose(T, np.eye(4)):
                # The collector falls back to identity when a camera has no calibration,
                # which would silently label camera-frame poses as robot-frame.
                print(f"    [WARN] cam2robot [{cam_name}] in metadata['{key}'] is identity — "
                      f"treating as uncalibrated")
                break
            print(f"    cam2robot [{cam_name}] from metadata['{key}']:\n{np.round(T, 6)}")
            return T

    fallback = _cfg_mapping(cfg, "cam2robot_fallback")
    path = fallback.get(cam_name)
    if path is not None:
        T = np.load(path)
        assert T.shape == (4, 4)
        print(f"    [WARN] cam2robot [{cam_name}] from fallback file {path}:\n{np.round(T, 6)}")
        return T

    raise ValueError(
        f"No cam→robot extrinsics for camera '{cam_name}'.\n"
        f"  Checked metadata keys: 'camera_to_robot_extrinsics', 'camera_extrinsics' "
        f"(present: {[k for k in ('camera_to_robot_extrinsics', 'camera_extrinsics') if meta.get(k)]}), "
        f"and cfg.cam2robot_fallback['{cam_name}'].\n"
        f"  Supply one by adding to the tracking config:\n"
        f"      cam2robot_fallback:\n"
        f"        {cam_name}: /path/to/cam2robot_4x4.npy"
    )


def get_depth_scale(meta: dict, cam_name: str, cfg) -> float:
    """Return depth scale (raw_uint16 × scale = metres).

    Priority: depth_scale_override > metadata > depth_scale_fallback.
    """
    override = _cfg_mapping(cfg, "depth_scale_override")
    if cam_name in override and override[cam_name] is not None:
        return float(override[cam_name])

    depth_scales = meta.get("depth_scale", {})
    if cam_name in depth_scales:
        return float(depth_scales[cam_name])

    fallback = _cfg_mapping(cfg, "depth_scale_fallback")
    if cam_name in fallback and fallback[cam_name] is not None:
        return float(fallback[cam_name])

    raise ValueError(
        f"No depth_scale for camera '{cam_name}' in override, metadata, or fallback config."
    )


def get_depth_range(cam_name: str, cfg) -> "tuple[float, float]":
    """Return the (min, max) valid depth range in METRES for a camera.

    Read from the `depth_range_m` mapping in the tracking config
    (cam_name -> [min_m, max_m]); either bound may be null to leave that side
    unbounded.  A camera absent from the mapping falls back to
    DEFAULT_DEPTH_RANGE_M, i.e. the previous "any positive depth" behaviour.
    """
    ranges = _cfg_mapping(cfg, "depth_range_m")
    entry = ranges.get(cam_name)
    if entry is None:
        return DEFAULT_DEPTH_RANGE_M

    lo, hi = entry
    lo = DEFAULT_DEPTH_RANGE_M[0] if lo is None else float(lo)
    hi = DEFAULT_DEPTH_RANGE_M[1] if hi is None else float(hi)
    if hi <= lo:
        raise ValueError(
            f"depth_range_m for camera '{cam_name}' is empty: max ({hi}) <= min ({lo})."
        )
    return lo, hi


def get_intrinsics(cam_name: str, cfg) -> dict:
    """Return {fx, fy, cx, cy} from camera_presets."""
    presets = OmegaConf.to_container(cfg.camera_presets, resolve=True)
    preset = presets.get(cam_name, {})
    for k in ("fx", "fy", "cx", "cy"):
        if k not in preset:
            raise ValueError(
                f"Intrinsic '{k}' not found for camera '{cam_name}'. "
                f"Add it to camera_presets in the config."
            )
    return {k: float(preset[k]) for k in ("fx", "fy", "cx", "cy")}


def get_depth_dir(recording_dir: Path, cam_name: str, cfg) -> Path:
    """Return depth data directory for a camera."""
    prefix_map = OmegaConf.to_container(cfg.camera_dir_prefix, resolve=True)
    prefix = prefix_map.get(cam_name, cam_name)
    return recording_dir / f"{prefix}_depth_data"


def get_color_dir(recording_dir: Path, cam_name: str, cfg) -> Path | None:
    """Return color image directory for a camera, or None if it doesn't exist."""
    prefix_map = OmegaConf.to_container(cfg.camera_dir_prefix, resolve=True)
    prefix = prefix_map.get(cam_name, cam_name)
    suffix = cfg.get("color_dir_suffix", "color_images")
    color_dir = recording_dir / f"{prefix}_{suffix}"
    return color_dir if color_dir.is_dir() else None


def get_mask_dir(recording_dir: Path, cam_name: str, cfg, obj_cfg) -> Path:
    """Return mask directory for a camera.

    Tries per-camera sub-directory first; falls back to the root masks dir
    (older recordings with flat mask structure).
    """
    masks_root = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir)
    per_cam = masks_root / cam_name
    if per_cam.is_dir():
        return per_cam
    return masks_root


def get_mesh_path(recording_dir: Path, cfg, obj_cfg) -> Path:
    """Return path to the mesh .obj file."""
    subdir = obj_cfg.get("mesh_subdir", cfg.mesh.subdir)
    return recording_dir / subdir / cfg.mesh.filename


def find_mesh_path(recording_dir: Path, cameras: list, cfg, obj_cfg) -> "Path | None":
    """Return mesh path, trying the configured subdir first then each camera in order."""
    p = get_mesh_path(recording_dir, cfg, obj_cfg)
    if p.exists():
        return p
    base = recording_dir / Path(cfg.mesh.subdir).parent
    for cam in cameras:
        candidate = base / cam / cfg.mesh.filename
        if candidate.exists():
            print(f"  [mesh] primary mesh not found; using {cam}: {candidate}")
            return candidate
    return None


def resolve_mesh_scale(recording_dir: Path, cfg) -> float:
    """Return mesh scale (metres/unit), loading from file if configured."""
    scale = float(cfg.mesh.scale)
    if cfg.mesh.scale_path is not None:
        sp = recording_dir / cfg.mesh.scale_path
        if sp.suffix.lower() == ".npy":
            scale = float(np.load(str(sp)))
        elif sp.suffix.lower() == ".npz":
            scale = float(np.load(str(sp), allow_pickle=True)["scale"])
        elif sp.suffix.lower() == ".json":
            with open(sp) as fh:
                scale = float(json.load(fh)["scale"])
        else:
            raise ValueError(f"Unsupported scale file format: {sp.suffix}")
        print(f"  Loaded mesh scale from {sp}: {scale}")
    return scale


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def discover_recordings(data_root: Path, objects_cfg):
    """Yield (instance_name, recording_dir) for every extracted recording found.

    For each category directory the function scans instance subdirectories
    (those that contain at least one extracted_recording_* folder) and yields
    all extracted recording paths within them.

    objects_cfg: list of category names or dicts, or None to scan all subdirs.
      - "orange"              → all instances under orange/
      - {"orange": ["orange_1"]}  → only orange_1 under orange/
      - null                  → all category directories in data_root
    """
    if objects_cfg is None:
        cats_with_filter = [(d.name, None) for d in sorted(data_root.iterdir()) if d.is_dir()]
    else:
        cats_with_filter = []
        for item in objects_cfg:
            if isinstance(item, str):
                cats_with_filter.append((item, None))
            else:
                # dict or OmegaConf DictConfig: {category: [instance, ...]}
                for cat, instances in item.items():
                    instance_filter = set(instances) if instances else None
                    cats_with_filter.append((cat, instance_filter))

    for cat, instance_filter in cats_with_filter:
        cat_dir = data_root / cat
        if not cat_dir.is_dir():
            print(f"[WARN] Category directory not found: {cat_dir}")
            continue

        for instance_dir in sorted(cat_dir.iterdir()):
            if not instance_dir.is_dir():
                continue
            if instance_filter is not None and instance_dir.name not in instance_filter:
                continue
            rec_dirs = sorted(
                d for d in instance_dir.iterdir()
                if d.is_dir() and d.name.startswith("extracted_recording")
            )
            for rec_dir in rec_dirs:
                yield instance_dir.name, rec_dir


# ---------------------------------------------------------------------------
# threed_object_poses writer — same contract as the online controller
# ---------------------------------------------------------------------------

def write_threed_object_poses(rec_dir: Path, cameras: List[str], cfg) -> None:
    """Reconstruct threed_object from per-camera pose NPZs and write it to
    threed_object/threed_object.npy in the same format the online
    controller uses: List[Dict[cam_name, ObjectPoseResult]], length = total recording frames.

    Frames for which no valid pose exists for a camera are omitted from that
    camera's dict (same as the online controller when tracking is not available).
    """
    # Determine total recording frame count from any available image folder.
    total_frames: Optional[int] = None
    for folder_name in ("digit_right_frames", "digit_left_frames"):
        folder = rec_dir / folder_name
        if folder.is_dir():
            total_frames = len(list(folder.glob("*.png")))
            break

    if not total_frames:
        print("  [SKIP] threed_object: could not determine total frame count")
        return

    # Load per-camera pose results.
    cam_results: Dict[str, tuple] = {}
    for cam_name in cameras:
        out_path = rec_dir / cfg.output_subdir / cfg.output_pattern.format(camera=cam_name)
        if not out_path.exists():
            continue
        data = np.load(str(out_path), allow_pickle=True)
        frame_idx   = data["frame_idx"]
        poses       = data["T_camera_from_cad"]
        fitness     = data["icp_fitness"]
        rmse        = data["icp_rmse"]
        T_robot     = data["T_robot_from_cad"] if "T_robot_from_cad" in data else None
        pca_scale   = data["pca_scale_matrix"] if "pca_scale_matrix" in data else np.eye(3)
        mesh_scale  = float(data["mesh_scale_scalar"]) if "mesh_scale_scalar" in data else 1.0
        # Silhouette agreement and register/track provenance. Absent from the
        # older ICP NPZs, so both stay optional — but for FoundationPose these
        # are the only signals that see a pose sitting on the wrong surface at
        # a plausible depth, which fitness and RMSE cannot distinguish.
        mask_iou    = data["mask_iou"] if "mask_iou" in data else None
        mode_used   = data["mode_used"] if "mode_used" in data else None
        gate_ok     = data["gate_ok"] if "gate_ok" in data else None
        # Which tracker produced these poses, for downstream ablation. Absent
        # from NPZs written before this was recorded — stays "unknown" rather
        # than defaulting to a guess, so an ablation cannot silently mislabel.
        tracker     = str(data["tracker"]) if "tracker" in data else "unknown"
        # Grasp gating + rotation-delta constraint (ICP script).
        grasped     = data["grasped"] if "grasped" in data else None
        rot_delta   = data["rot_delta_deg"] if "rot_delta_deg" in data else None
        rot_budget  = data["rot_budget_deg"] if "rot_budget_deg" in data else None
        rot_clamped = data["rot_clamped"] if "rot_clamped" in data else None
        results = [
            ObjectPoseResult(
                pose_matrix=poses[i],
                mesh=None,
                extras={
                    "fitness":           float(fitness[i]),
                    "icp_rmse":          float(rmse[i]),
                    "pca_scale_matrix":  pca_scale,
                    "mesh_scale_scalar": mesh_scale,
                    "tracker":           tracker,
                    **( {"T_robot_from_cad": T_robot[i]} if T_robot is not None else {} ),
                    **( {"mask_iou": float(mask_iou[i])} if mask_iou is not None else {} ),
                    **( {"mode_used": str(mode_used[i])} if mode_used is not None else {} ),
                    **( {"gate_ok": bool(gate_ok[i])} if gate_ok is not None else {} ),
                    **( {"grasped": bool(grasped[i])} if grasped is not None else {} ),
                    **( {"rot_delta_deg": float(rot_delta[i])} if rot_delta is not None else {} ),
                    **( {"rot_budget_deg": float(rot_budget[i])} if rot_budget is not None else {} ),
                    **( {"rot_clamped": bool(rot_clamped[i])} if rot_clamped is not None else {} ),
                },
            )
            for i in range(len(frame_idx))
        ]
        cam_results[cam_name] = (frame_idx, results)

    if not cam_results:
        print("  [SKIP] threed_object: no per-camera NPZ outputs found")
        return

    # Build List[Dict[cam_name, ObjectPoseResult]], one dict per recording frame.
    poses_by_frame: List[Dict[str, ObjectPoseResult]] = [{} for _ in range(total_frames)]
    for cam_name, (frame_idx_arr, results) in cam_results.items():
        for i, f in enumerate(frame_idx_arr):
            if 0 <= f < total_frames:
                poses_by_frame[f][cam_name] = results[i]

    out_dir = rec_dir / "threed_object"
    out_dir.mkdir(exist_ok=True)
    np.save(str(out_dir / "threed_object.npy"), np.array(poses_by_frame, dtype=object))
    print(f"  Saved threed_object ({total_frames} frames) → {out_dir / 'threed_object.npy'}")
