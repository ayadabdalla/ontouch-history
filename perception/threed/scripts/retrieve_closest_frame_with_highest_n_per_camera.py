"""
retrieve_closest_frame_with_highest_n_per_camera.py

For every extracted recording under the data root, and for each camera
(orbbec, rs_D405, rs_D435), find the frame with the highest distance-normalised
mask coverage and save the corresponding color image, depth array, and mask to
a per-recording output folder.

See README.md (Step 1 — Best-frame selection) for the scoring formula, blur
gating, and known assumptions.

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

# How many lower-score frames to scan (in score order) when every close-score
# candidate turns out to be blurry.
BLUR_MAX_CANDIDATES = int(OmegaConf.select(cfg, "blur_max_candidates", default=25))
# A candidate must reach at least this fraction of the sharpest variance-of-
# Laplacian seen in its candidate pool to count as "sharp" (absolute variance
# is not comparable across cameras/resolutions or tiny mask crops, so the
# threshold is calibrated per recording/camera instead of a fixed constant).
BLUR_RELATIVE_FRACTION = float(OmegaConf.select(cfg, "blur_relative_fraction", default=0.85))
# Absolute sanity floor (rejects a degenerate/unreadable crop even if it's the
# "sharpest" in an otherwise uniformly bad pool).
BLUR_ABS_FLOOR = float(OmegaConf.select(cfg, "blur_abs_floor", default=5.0))
# Padding (pixels) added around the mask bounding box before measuring blur.
BLUR_MASK_PAD_PX = int(OmegaConf.select(cfg, "blur_mask_pad_px", default=15))

# cam_key -> (color_images_dir, depth_npy_rel, depth_scale_rel | None)
# depth_scale_rel: .npy file with per-frame scale factors. Its convention is
#   NOT consistent across recordings in this dataset — some store the native
#   pyrealsense2 depth_frame.get_units() value directly (metres per raw unit,
#   e.g. 1e-4 for D405), others store its reciprocal (raw units per metre,
#   e.g. 10000), depending on which version of the collection script produced
#   the recording (see robot_3d_interactive_control_cv2.py's
#   camera_depth_data_scale). depth_to_meters() below detects which form it's
#   in rather than assuming one.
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

# Fallback metres-per-raw-unit when a recording's depth_scale.npy is missing —
# the native pyrealsense2 depth_frame.get_units() value for each sensor.
DEPTH_SCALE_FALLBACK = {
    "rs_D405": 1e-4,
    "rs_D435": 1e-3,
}


def find_extracted_dirs(root: str):
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


def depth_to_meters(depth_raw: np.ndarray, scale) -> np.ndarray:
    """Convert a raw depth frame to float32 metres.

    `scale` may be either metres-per-raw-unit or its reciprocal (see CAM_MAP
    comment above) — a genuine metres-per-unit value for these sensors is
    always << 1, so scale >= 1 unambiguously means it's the reciprocal form.
    """
    if scale is None:
        return depth_raw.astype(np.float32) * 1e-3  # orbbec: mm -> m
    scale = float(np.asarray(scale).flat[0])
    metres_per_unit = scale if scale < 1.0 else 1.0 / scale
    return depth_raw.astype(np.float32) * metres_per_unit


def compute_scores(masks: np.ndarray, depth_all: np.ndarray, depth_scales) -> np.ndarray:
    """
    Returns a (N,) score array: n_valid_pixels × mean_depth_metres².

    masks        : (N, H, W) uint8
    depth_all    : (N, H, W) raw depth
    depth_scales : scalar or (N,) array of scale factors (see depth_to_meters
                   for the metres-per-unit / units-per-metre auto-detection),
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


def masked_sharpness(color_path: str, mask, pad: int = BLUR_MASK_PAD_PX) -> float:
    """
    Blur metric restricted to the object: variance of the Laplacian of the
    grayscale image, pooled only over pixels the mask actually covers. Higher
    is sharper.

    Measuring over the whole frame is misleading here — static, high-contrast
    background clutter (robot arm, tripod, gripper LEDs, black/white
    background) produces a large Laplacian response regardless of whether the
    object itself is motion-blurred, since the object's mask is often a small
    fraction of the frame. Cropping to the mask's bounding box alone is not
    enough either: a rectangular bbox around a non-rectangular mask still
    includes plenty of background pixels near the object (e.g. a bright
    gripper LED sitting just outside a round fruit's silhouette but inside
    its bbox), and that was enough by itself to make an actually-blurry frame
    register as the sharpest in its pool. `pad` is applied only to give the
    Laplacian convolution context near the mask boundary (avoids edge-of-crop
    artifacts) — the variance itself is pooled strictly over mask==True
    pixels, so nothing outside the object's own silhouette can contribute.
    """
    img = cv2.imread(color_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    binary = mask > 0 if mask is not None else None
    if binary is None or not binary.any():
        return float(cv2.Laplacian(img, cv2.CV_64F).var())
    ys, xs = np.where(binary)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad, img.shape[0] - 1)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad, img.shape[1] - 1)
    crop = img[y0:y1 + 1, x0:x1 + 1]
    crop_mask = binary[y0:y1 + 1, x0:x1 + 1]
    if crop.size == 0:
        return 0.0
    lap = cv2.Laplacian(crop, cv2.CV_64F)
    object_pixels = lap[crop_mask]
    return float(object_pixels.var()) if object_pixels.size else float(lap.var())


def select_sharp_frame(scores: np.ndarray, raw_n_all: np.ndarray, masks, rec_dir: str, color_dir: str):
    """
    Pick the best frame among those with mask score close to the max, rejecting
    blurry frames along the way. Within the close-score set, candidates are
    tried in order of raw pixel count (closest perspective first, matching the
    non-blur-aware ordering). If every close-score frame is blurry, the search
    widens to the next `BLUR_MAX_CANDIDATES` frames by score.

    "Sharp enough" is relative, not an absolute constant: sharpness is
    measured for every candidate in the combined pool (close-score set +
    widened score-order set), and a candidate must reach at least
    `BLUR_RELATIVE_FRACTION` of the pool's best sharpness (with an absolute
    `BLUR_ABS_FLOOR` sanity check) to be accepted. Absolute variance-of-
    Laplacian isn't comparable across cameras/resolutions or tiny mask crops,
    so a fixed universal threshold either rejects nothing or rejects
    everything depending on the recording.

    Returns (frame_idx, raw_n, sharpness, used_fallback).
    """
    best_score = scores.max()
    close = np.where(scores >= best_score * (1.0 - CLOSE_SCORE_FRACTION))[0]
    close = close[np.argsort(-raw_n_all[close])]

    order = np.argsort(-scores)
    order = order[scores[order] > 0][:BLUR_MAX_CANDIDATES]

    pool = list(dict.fromkeys(int(i) for i in np.concatenate([close, order])))

    sharpness_by_idx = {}
    for idx in pool:
        color_path = os.path.join(rec_dir, color_dir, f"{idx:05d}.png")
        if not os.path.exists(color_path):
            continue
        sharpness_by_idx[idx] = masked_sharpness(color_path, masks[idx])

    if not sharpness_by_idx:
        idx = int(close[0]) if len(close) else int(np.argmax(scores))
        return idx, int(raw_n_all[idx]), 0.0, True

    min_sharpness = max(BLUR_ABS_FLOOR, BLUR_RELATIVE_FRACTION * max(sharpness_by_idx.values()))

    for candidates, is_fallback in ((close, False), (order, True)):
        for idx in candidates:
            idx = int(idx)
            var = sharpness_by_idx.get(idx)
            if var is not None and var >= min_sharpness:
                return idx, int(raw_n_all[idx]), var, is_fallback

    # Every candidate examined fell short: fall back to the sharpest one seen.
    idx = max(sharpness_by_idx, key=sharpness_by_idx.get)
    return idx, int(raw_n_all[idx]), sharpness_by_idx[idx], True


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
                depth_scales = (
                    np.load(scale_path, allow_pickle=True) if os.path.exists(scale_path)
                    else DEPTH_SCALE_FALLBACK[cam_key]
                )
            else:
                depth_scales = None  # orbbec: handled as mm in depth_to_meters

        if depth_all is not None:
            scores = compute_scores(masks, depth_all, depth_scales)
        else:
            scores = np.array([float((m > 0).sum()) for m in masks])

        raw_n_all = np.array([0 if m is None else int((m > 0).sum()) for m in masks], dtype=np.int64)

        # Among frames with score within CLOSE_SCORE_FRACTION of the best,
        # prefer the closest perspective (highest raw pixel count), skipping
        # any candidate whose color image is blurry.
        best_idx, raw_n, sharpness, used_blur_fallback = select_sharp_frame(
            scores, raw_n_all, masks, rec_dir, color_dir
        )
        if used_blur_fallback:
            print(f"  [warn] {cam_key}: preferred frames were blurry, fell back to frame {best_idx} "
                  f"(sharpness={sharpness:.1f})")

        summary[cam_key] = {
            "frame_idx": best_idx,
            "mask_n": raw_n,
            "score": float(scores[best_idx]),
            "sharpness": sharpness,
            "blurry_fallback": used_blur_fallback,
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

        print(f"  {cam_key}: frame {best_idx}, mask_n={raw_n}, score={scores[best_idx]:.4f}, "
              f"sharpness={sharpness:.1f}")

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
