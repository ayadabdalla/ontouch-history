"""
retrieve_closest_frame_with_highest_n_per_camera.py

For every extracted recording under the data root, and for each camera
(orbbec, rs_D405, rs_D435): among frames whose mask is close to the
recording's largest visible size for that camera, shortlist the closest few
to the camera and keep the least blurry of those. Save the corresponding
color image, depth array, and mask to a per-recording output folder.

See README.md (Step 1 — Best-frame selection) for the selection rule and
known assumptions.

Output layout per recording:
    <recording_dir>/threed_object/
        best_frames.json          – frame indices + mask size / depth per camera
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

# A candidate frame's mask must be at least this fraction of the recording's
# reference "largest visible" size (see MASK_SIZE_PERCENTILE below) to be
# eligible — this is the visibility/occlusion gate.
CLOSEST_MASK_FRACTION = float(OmegaConf.select(cfg, "closest_mask_fraction", default=0.9))
# Percentile (not the literal max) of raw mask pixel counts used as the
# recording's reference "largest visible" size. A real large/unoccluded view
# of the object recurs across a run of consecutive frames (the same pose
# held for several frames), so it survives a high percentile. A single
# frame's segmentation glitch (mask spuriously covering far more than the
# object for one frame) does not recur and gets excluded by the percentile
# instead of setting an unreachable bar for every other frame.
MASK_SIZE_PERCENTILE = float(OmegaConf.select(cfg, "mask_size_percentile", default=99.0))

# Of the eligible frames, how many of the closest (by mean depth) to compare
# for blur before picking one. Being closest doesn't guarantee being sharp —
# the object can be caught mid-motion right as it passes through its closest
# point — so we shortlist a handful of near-closest candidates and let
# sharpness break the tie, instead of trusting depth alone.
N_CLOSEST_CANDIDATES = int(OmegaConf.select(cfg, "n_closest_candidates", default=5))
# Reference size (long side, px) every masked crop is resized to before
# measuring variance-of-Laplacian. Raw variance-of-Laplacian isn't
# comparable across differently-sized masks: the same real focus quality
# reads as smaller variance the more pixels the object's texture is spread
# over, and larger for a tiny mask. Resizing every crop to a common
# reference size removes that scale dependence.
BLUR_SHARPNESS_REF_SIZE = int(OmegaConf.select(cfg, "blur_sharpness_ref_size", default=200))
# Erosion radius (px, at the resized reference scale) stripped from the mask
# boundary before pooling the Laplacian variance. Resizing blends
# neighbouring pixels via interpolation, so a bright object just outside the
# mask (a gripper LED, a specular highlight) can bleed into the resampled
# pixels just inside it, inflating variance from boundary contamination
# rather than genuine object texture. Eroding the boundary ring out keeps
# the statistic restricted to interior texture.
BLUR_SHARPNESS_ERODE_PX = int(OmegaConf.select(cfg, "blur_sharpness_erode_px", default=2))
# Padding (px) added around the mask bounding box before resizing. Without
# it, the resize has no real neighbouring pixels near the mask boundary to
# sample and border-replicates the crop's own edge instead — that synthetic
# extension turned out to *not* be removed by the erosion above (verified:
# dropping this padding let a motion-blurred, LED-adjacent frame outscore a
# genuinely sharp one again). The erosion above then strips out whichever
# contamination the padding brought in (real LEDs) or the crop edge would
# have introduced on its own.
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


def compute_mean_depths(masks: np.ndarray, depth_all: np.ndarray, depth_scales) -> np.ndarray:
    """
    Returns a (N,) array of mean depth (metres) over each frame's valid
    masked pixels; np.inf where the frame has no mask or no valid depth.

    masks        : (N, H, W) uint8
    depth_all    : (N, H, W) raw depth
    depth_scales : scalar or (N,) array of scale factors (see depth_to_meters
                   for the metres-per-unit / units-per-metre auto-detection),
                   or None for orbbec (mm → m via 1e-3)
    """
    N = len(masks)
    mean_depths = np.full(N, np.inf, dtype=np.float64)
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
        if valid.any():
            mean_depths[t] = depth_m[valid].mean()
    return mean_depths


def masked_sharpness(color_path: str, mask, pad: int = BLUR_MASK_PAD_PX,
                      ref_size: int = BLUR_SHARPNESS_REF_SIZE,
                      erode_px: int = BLUR_SHARPNESS_ERODE_PX) -> float:
    """
    Blur metric restricted to the object: variance of the Laplacian of the
    grayscale image, pooled only over pixels the mask covers. Higher is
    sharper. The mask's padded bounding box is resized to a fixed reference
    size first (raw variance-of-Laplacian isn't comparable across
    differently-sized masks — see BLUR_SHARPNESS_REF_SIZE above), then a
    boundary ring is eroded off after resizing to strip out interpolation
    bleed from bright background just outside the mask (see
    BLUR_SHARPNESS_ERODE_PX and BLUR_MASK_PAD_PX above).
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
    h, w = crop.shape
    scale = ref_size / max(h, w)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    crop_r = cv2.resize(crop, (new_w, new_h), interpolation=interp)
    mask_r = cv2.resize(crop_mask.astype(np.uint8), (new_w, new_h),
                         interpolation=cv2.INTER_NEAREST)
    if erode_px > 0:
        kernel = np.ones((erode_px * 2 + 1, erode_px * 2 + 1), np.uint8)
        eroded = cv2.erode(mask_r, kernel)
        if eroded.any():
            mask_r = eroded
    mask_r = mask_r.astype(bool)
    lap = cv2.Laplacian(crop_r, cv2.CV_64F)
    object_pixels = lap[mask_r]
    return float(object_pixels.var()) if object_pixels.size else float(lap.var())


def select_closest_frame(raw_n_all: np.ndarray, mean_depths: np.ndarray, masks, rec_dir: str, color_dir: str):
    """
    Among frames whose mask is at least CLOSEST_MASK_FRACTION of the
    recording's reference "largest visible" size (see MASK_SIZE_PERCENTILE
    above), shortlist the N_CLOSEST_CANDIDATES closest to the camera and
    return the least blurry of those. Being closest doesn't guarantee being
    sharp — the object can be caught mid-motion right at its closest point —
    so sharpness breaks the tie among a handful of near-closest candidates
    rather than trusting depth alone.

    Falls back to the frame with the largest mask if no eligible frame has
    valid depth, or if no frame has a mask at all.
    """
    valid = raw_n_all > 0
    if not valid.any():
        return int(np.argmax(raw_n_all))

    reference_size = np.percentile(raw_n_all[valid], MASK_SIZE_PERCENTILE)
    threshold = CLOSEST_MASK_FRACTION * reference_size

    eligible = np.where((raw_n_all >= threshold) & np.isfinite(mean_depths))[0]
    if len(eligible) == 0:
        # No candidate has usable depth: just take the largest mask.
        return int(np.argmax(raw_n_all))

    closest = eligible[np.argsort(mean_depths[eligible])][:N_CLOSEST_CANDIDATES]

    best_idx, best_sharpness = None, -1.0
    for idx in closest:
        idx = int(idx)
        color_path = os.path.join(rec_dir, color_dir, f"{idx:05d}.png")
        if not os.path.exists(color_path):
            continue
        sharpness = masked_sharpness(color_path, masks[idx])
        if sharpness > best_sharpness:
            best_idx, best_sharpness = idx, sharpness

    return best_idx if best_idx is not None else int(closest[0])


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
        raw_n_all = np.array([0 if m is None else int((m > 0).sum()) for m in masks], dtype=np.int64)

        depth_path = os.path.join(rec_dir, depth_rel)
        if not os.path.exists(depth_path):
            print(f"  [warn] depth file not found, falling back to largest mask: {depth_path}")
            depth_all = None
            mean_depths = np.full(len(masks), np.inf, dtype=np.float64)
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
            mean_depths = compute_mean_depths(masks, depth_all, depth_scales)

        best_idx = select_closest_frame(raw_n_all, mean_depths, masks, rec_dir, color_dir)
        depth_m = mean_depths[best_idx]

        summary[cam_key] = {
            "frame_idx": best_idx,
            "mask_n": int(raw_n_all[best_idx]),
            "depth_m": float(depth_m) if np.isfinite(depth_m) else None,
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

        depth_str = f"{depth_m:.3f}" if np.isfinite(depth_m) else "n/a"
        print(f"  {cam_key}: frame {best_idx}, mask_n={raw_n_all[best_idx]}, depth={depth_str}")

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
