"""
retrieve_closest_frame_with_highest_n_per_camera.py

For every extracted recording under the d2t_data root, and for each camera
(orbbec, rs_D405, rs_D435), find the frame with the highest distance-normalised
mask coverage and save the corresponding color image, depth array, and mask to
a per-recording output folder.

Scoring
-------
Raw mask pixel count is proportional to 1/d² (perspective projection), so a
frame where the object is close to the camera wins trivially even if the view
is poor.  We correct for this by weighting each frame's pixel count by the
squared mean depth of the masked region:

    score(t) = n_valid(t) × mean_depth_meters(t)²

where n_valid(t) is the number of mask pixels that have a valid (>0) depth
reading at frame t.  This approximates the solid-angle coverage of the object
independent of camera–object distance.

Output layout per recording:
    <recording_dir>/threed_object/
        best_frames.json          – frame indices + raw/normalised scores per camera
        {cam}_color.png
        {cam}_depth.npy
        {cam}_mask.png
"""

import json
import os
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf

_DEFAULT_CFG = os.path.join(os.path.dirname(__file__), "..", "cfg", "create_threed_object_mesh.yaml")
cfg = OmegaConf.load(sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_CFG)

DATA_ROOT = cfg.data_root
OVERWRITE = bool(OmegaConf.select(cfg, "overwrite", default=False))
OUTPUT_SUBDIR = "threed_object"

# Among frames whose normalised score is within this fraction of the best,
# prefer the one with the most raw mask pixels (closest perspective).
CLOSE_SCORE_FRACTION = 0.10

# cam_key -> (color_images_dir, depth_npy_rel, depth_scale_rel | None)
# depth_scale_rel: .npy file with per-frame scale factors (metres per raw unit).
#   orbbec depth is already float32 in millimetres → fixed scale 1e-3 m/mm.
CAM_MAP = {
    "orbbec": (
        "orbbec_color_images",
        "orbbec_depth_data/orbbec_depth_data.npy",
        None,           # float32 mm → scale = 1e-3 applied below
    ),
    "rs_D405": (
        "rsD405_color_images",
        "rsD405_depth_data/rsD405_depth_data.npy",
        "rsD405_depth_scale/rsD405_depth_scale.npy",
    ),
    "rs_D435": (
        "rsD435_color_images",
        "rsD435_depth_data/rsD435_depth_data.npy",
        "rsD435_depth_scale/rsD435_depth_scale.npy",
    ),
}


def find_extracted_dirs(root: str):
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


def depth_to_meters(depth_raw: np.ndarray, scale) -> np.ndarray:
    """Convert a raw depth frame to float32 metres."""
    if scale is None:
        return depth_raw.astype(np.float32) * 1e-3  # orbbec: mm -> m
    return depth_raw.astype(np.float32) * float(np.asarray(scale).flat[0])


def compute_scores(masks: np.ndarray, depth_all: np.ndarray, depth_scales) -> np.ndarray:
    """
    Returns a (N,) score array: n_valid_pixels × mean_depth_metres².

    masks        : (N, H, W) uint8
    depth_all    : (N, H, W) raw depth
    depth_scales : scalar or (N,) array of scale factors (m per raw unit),
                   or None for orbbec (mm → m via 1e-3)
    """
    N = len(masks)
    scores = np.zeros(N, dtype=np.float64)
    for t in range(N):
        if masks[t] is None:
            continue
        binary = masks[t] > 0
        if not binary.any():
            continue
        scale_t = None if depth_scales is None else (
            depth_scales[t] if hasattr(depth_scales, "__len__") else depth_scales
        )
        depth_m = depth_to_meters(depth_all[t], scale_t)
        valid = binary & (depth_m > 0)
        if not valid.any():
            # Fall back to raw pixel count (no depth info for this frame)
            scores[t] = float(binary.sum())
            continue
        mean_d = depth_m[valid].mean()
        scores[t] = float(valid.sum()) * mean_d ** 2
    return scores


def process_recording(rec_dir: str) -> None:
    masks_path = os.path.join(rec_dir, "segmentation_masks", "segmentation_masks.npy")
    if not os.path.exists(masks_path):
        print(f"  [skip] no segmentation_masks: {masks_path}")
        return

    raw = np.load(masks_path, allow_pickle=True)
    if raw.ndim == 0:
        masks_dict = raw.item()  # old format: 0-d array wrapping {cam: (N,H,W)}
    else:
        # new format: (N,) array of per-frame {cam: (H,W)} dicts → {cam: (N,H,W)}
        masks_dict = {}
        for frame_dict in raw:
            for cam, mask in frame_dict.items():
                masks_dict.setdefault(cam, []).append(mask)
        masks_dict = {cam: np.array(frames, dtype=object) for cam, frames in masks_dict.items()}

    out_dir = os.path.join(rec_dir, OUTPUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    summary = {}

    for cam_key, (color_dir, depth_rel, scale_rel) in CAM_MAP.items():
        if cam_key not in masks_dict:
            print(f"  [skip] camera {cam_key} not in masks")
            continue

        masks = masks_dict[cam_key]  # (N, H, W) uint8

        depth_path = os.path.join(rec_dir, depth_rel)
        if not os.path.exists(depth_path):
            print(f"  [warn] depth file not found, falling back to raw pixel count: {depth_path}")
            depth_all = None
            depth_scales = None
        else:
            depth_all = np.load(depth_path, allow_pickle=True)
            if scale_rel is not None:
                scale_path = os.path.join(rec_dir, scale_rel)
                depth_scales = np.load(scale_path, allow_pickle=True) if os.path.exists(scale_path) else 1e-3
            else:
                depth_scales = None  # orbbec: handled as mm in depth_to_meters

        if depth_all is not None:
            scores = compute_scores(masks, depth_all, depth_scales)
        else:
            scores = np.array([float((m > 0).sum()) for m in masks])

        raw_n_all = np.array([0 if m is None else int((m > 0).sum()) for m in masks], dtype=np.int64)

        # Among frames with score within CLOSE_SCORE_FRACTION of the best,
        # prefer the closest perspective (highest raw pixel count).
        best_score = scores.max()
        close = scores >= best_score * (1.0 - CLOSE_SCORE_FRACTION)
        best_idx = int(np.argmax(np.where(close, raw_n_all, -1)))
        raw_n = int(raw_n_all[best_idx])

        summary[cam_key] = {
            "frame_idx": best_idx,
            "mask_n": raw_n,
            "score": float(scores[best_idx]),
        }

        # --- color image ---
        color_path = os.path.join(rec_dir, color_dir, f"{best_idx:05d}.png")
        if os.path.exists(color_path):
            color_img = cv2.imread(color_path, cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(out_dir, f"{cam_key}_color.png"), color_img)
        else:
            print(f"  [warn] color image not found: {color_path}")

        # --- depth ---
        if depth_all is not None:
            np.save(os.path.join(out_dir, f"{cam_key}_depth.npy"), depth_all[best_idx])

        # --- mask ---
        mask = masks[best_idx]
        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(out_dir, f"{cam_key}_mask.png"), mask_uint8)

        print(f"  {cam_key}: frame {best_idx}, mask_n={raw_n}, score={scores[best_idx]:.4f}")

    with open(os.path.join(out_dir, "best_frames.json"), "w") as f:
        json.dump(summary, f, indent=2)


SKIP_CATEGORIES = set(OmegaConf.to_container(cfg.skip_categories, resolve=True))


def main():
    for rec_dir in find_extracted_dirs(DATA_ROOT):
        parts = rec_dir.split(os.sep)
        if any(p in SKIP_CATEGORIES for p in parts):
            print(f"[skip] category excluded: {rec_dir}")
            continue
        out_dir = os.path.join(rec_dir, OUTPUT_SUBDIR)
        if not OVERWRITE and os.path.exists(os.path.join(out_dir, "best_frames.json")):
            print(f"[skip] already done: {rec_dir}")
            continue
        print(f"Processing: {rec_dir}")
        try:
            process_recording(rec_dir)
        except Exception as e:
            print(f"  [error] {rec_dir}: {e}")


if __name__ == "__main__":
    main()
