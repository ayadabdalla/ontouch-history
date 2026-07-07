# --- minimal contact pipeline (whole frame, rotated, digits aligned) --------
import os
from glob import glob
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import OpenEXR, Imath
import imageio.v3 as iio
from omegaconf import OmegaConf

# ========== I/O ==========
def read_exr_y(path: str) -> np.ndarray:
    """Read float32 EXR depth from single 'Y' channel; zeros -> NaN (invalid)."""
    f = OpenEXR.InputFile(path)
    dw = f.header()['dataWindow']
    W = dw.max.x - dw.min.x + 1
    H = dw.max.y - dw.min.y + 1
    raw = f.channel('Y', Imath.PixelType(Imath.PixelType.FLOAT))
    d = np.frombuffer(raw, dtype=np.float32).reshape(H, W)
    f.close()
    return np.where(d > 0.0, d, np.nan)  # ignore background zeros


def read_depth_png(path: str, far_clip_m: float = 10.0) -> np.ndarray:
    """
    Read 16-bit PNG depth saved in millimeters; return float32 in meters with NaN for invalid.
    Invalid = zeros OR large sentinels (>= far_clip_m, e.g., 50.082 m backgrounds).
    """
    depth_mm = iio.imread(path).astype(np.uint16)
    depth_m = depth_mm.astype(np.float32) / 1000.0  # back to meters

    invalid = (depth_mm == 0) | (depth_m >= far_clip_m)
    depth_m[invalid] = np.nan
    return depth_m


def list_depth_files(folder: str, cam_tag: str):
    return sorted(glob(os.path.join(folder, f"*{cam_tag}*_*_depth.png")),
                  key=lambda p: os.path.basename(p))

def load_rgb(folder: str, contains: str):
    files = [p for p in glob(os.path.join(folder, "*"))
             if contains in os.path.basename(p) and "_depth." not in p]
    return [Image.open(p) for p in sorted(files, key=lambda p: os.path.basename(p))]

# ========== contact detection (whole frame) ==========
def contact_indices(depths, contact_max_m=0.030):
    """
    'Contact' if median(valid) <= contact_max_m.
    Valid = finite (zeros/sentinels already -> NaN at read time).
    """
    idxs = []
    for i, d in enumerate(depths):
        if d is None:
            continue
        valid = np.isfinite(d)
        if valid.sum() == 0:
            continue
        if 0.0 <= float(np.median(d[valid])) <= contact_max_m:
            idxs.append(i)
    return idxs

# ========== visualization helpers ==========
def depth_to_color(d: np.ndarray):
    """
    Normalize per-frame over valid (non-NaN) pixels only, then colormap.
    Returns both the color image and the (lo, hi) scaling used.
    """
    valid = np.isfinite(d)
    if valid.sum() == 0:
        H, W = d.shape
        return np.zeros((H, W, 3), np.uint8), (0.0, 1.0)

    vals = d[valid]
    lo, hi = np.percentile(vals, [1, 99])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((d - lo) / (hi - lo), 0, 1)
    norm[~valid] = 0
    img8 = (norm * 255).astype(np.uint8)
    return cv2.applyColorMap(img8, cv2.COLORMAP_TURBO), (lo, hi)


def make_colorbar(lo: float, hi: float, width=400, height=40):
    """Create a horizontal colorbar with text labels for lo/hi (in mm)."""
    gradient = np.linspace(0, 255, width, dtype=np.uint8)
    bar = np.tile(gradient, (height, 1))
    bar_color = cv2.applyColorMap(bar, cv2.COLORMAP_TURBO)

    # Add text labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(bar_color, f"{lo*1000:.0f} mm", (5, height-10),
                font, 0.6, (255,255,255), 1, cv2.LINE_AA)
    text = f"{hi*1000:.0f} mm"
    text_size, _ = cv2.getTextSize(text, font, 0.6, 1)
    cv2.putText(bar_color, text, (width - text_size[0] - 5, height-10),
                font, 0.6, (255,255,255), 1, cv2.LINE_AA)
    return bar_color

def to_bgr(pil_img):
    """Convert PIL Image (RGB) to OpenCV BGR ndarray."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def resize_to(img, W, H):
    """Resize numpy image to (W,H)."""
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

# ========== viewer (digit_left=LEFT, digit_right=RIGHT; rotate 180) ==========
def show_samples(rgb_left, rgb_right, depths_left, depths_right,
                 digit_left, digit_right,
                 L_idx, R_idx,
                 rotate_cam_180=True, rotate_depth_180=True,
                 flip_x_sides=(),
                 max_show=10,
                 require_both=False):
    """
    If require_both=True, only show frames where BOTH sides are in contact (intersection).
    Otherwise, show the union (default legacy behavior).
    """
    indices = sorted((set(L_idx) & set(R_idx)) if require_both else (set(L_idx) | set(R_idx)))
    if not indices:
        print("No frames to display with the selected contact condition.")
        return

    # Base sizes from first left/right RGB (for consistent panels)
    H_L, W_L = np.array(rgb_left[0]).shape[:2]
    H_R, W_R = np.array(rgb_right[0]).shape[:2]

    for i in indices[:max_show]:
        # --- Left side ---
        L  = to_bgr(rgb_left[i])
        Ld, (lo_L, hi_L) = depth_to_color(depths_left[i])
        if rotate_cam_180:
            L = cv2.flip(L, 0)
        if rotate_depth_180:
            Ld = cv2.flip(Ld, 0)
        if "left" in flip_x_sides:
            L = cv2.flip(L, 1)
            Ld = cv2.flip(Ld, 1)
        D_left = to_bgr(digit_left[i])
        L, Ld, D_left = [resize_to(x, W_L, H_L) for x in (L, Ld, D_left)]
        top = cv2.hconcat([L, Ld, D_left])

        # --- Right side ---
        R  = to_bgr(rgb_right[i])
        Rd, (lo_R, hi_R) = depth_to_color(depths_right[i])
        if rotate_cam_180:
            R = cv2.flip(R, 0)
        if rotate_depth_180:
            Rd = cv2.flip(Rd, 0)
        if "right" in flip_x_sides:
            R = cv2.flip(R, 1)
            Rd = cv2.flip(Rd, 1)
        D_right = to_bgr(digit_right[i])
        R, Rd, D_right = [resize_to(x, W_R, H_R) for x in (R, Rd, D_right)]
        bottom = cv2.hconcat([R, Rd, D_right])

        # --- Combine with legend ---
        canvas = cv2.vconcat([top, bottom])
        lo = min(lo_L, lo_R)
        hi = max(hi_L, hi_R)
        colorbar = make_colorbar(lo, hi, width=canvas.shape[1], height=40)
        canvas = cv2.vconcat([canvas, colorbar])

        cv2.imshow("TOP: Left (RGB|Depth|Digit_left)   BOTTOM: Right (RGB|Depth|Digit_right) + Legend", canvas)
        key = cv2.waitKey(0)  # press ESC to quit
        if key == 27:
            break
    cv2.destroyAllWindows()

# ========== depth sanity stats ==========
def per_image_stats(meters: np.ndarray):
    finite = np.isfinite(meters)
    n = meters.size
    n_valid = int(finite.sum())
    n_nan = n - n_valid
    if n_valid == 0:
        return dict(n=n, n_valid=0, n_nan=n, min=np.nan, p1=np.nan, median=np.nan,
                    p99=np.nan, max=np.nan, mean=np.nan, frac_gt1=np.nan, frac_gt2=np.nan, frac_gt10=np.nan)
    vals = meters[finite]
    return dict(
        n=n,
        n_valid=n_valid,
        n_nan=n_nan,
        min=float(np.min(vals)),
        p1=float(np.percentile(vals, 1)),
        median=float(np.median(vals)),
        p99=float(np.percentile(vals, 99)),
        max=float(np.max(vals)),
        mean=float(np.mean(vals)),
        frac_gt1=float((vals > 1.0).mean()),
        frac_gt2=float((vals > 2.0).mean()),
        frac_gt10=float((vals > 10.0).mean()),
    )

def summarize_side(side_name, folder, cam_tag, far_clip_m=10.0):
    paths = list_depth_files(folder, cam_tag)
    print(f"\n=== {side_name} depth: {len(paths)} files ===")
    if not paths:
        return

    global_vals = []
    total_pixels = total_valid = total_nan = 0
    outliers = []

    for i, p in enumerate(paths):
        m = read_depth_png(p, far_clip_m=far_clip_m)
        st = per_image_stats(m)
        total_pixels += st["n"]
        total_valid  += st["n_valid"]
        total_nan    += st["n_nan"]

        if i < 3:
            print(f"[{i:03d}] {os.path.basename(p)}  "
                  f"min={st['min']:.4f}  p1={st['p1']:.4f}  median={st['median']:.4f}  "
                  f"p99={st['p99']:.4f}  max={st['max']:.4f}  valid%={(st['n_valid']/st['n']*100):.2f}  "
                  f">1m={st['frac_gt1']*100:.2f}%  >2m={st['frac_gt2']*100:.2f}%  >10m={st['frac_gt10']*100:.2f}%")

        finite_vals = m[np.isfinite(m)]
        if finite_vals.size:
            if finite_vals.size > 100_000:
                idx = np.random.choice(finite_vals.size, 100_000, replace=False)
                finite_vals = finite_vals[idx]
            global_vals.append(finite_vals)

        if not np.isnan(st["max"]) and st["max"] > max(10.0, far_clip_m):
            outliers.append((st["max"], os.path.basename(p)))

    if global_vals:
        global_vals = np.concatenate(global_vals, axis=0)
        g_min   = float(np.min(global_vals))
        g_p1    = float(np.percentile(global_vals, 1))
        g_med   = float(np.median(global_vals))
        g_p99   = float(np.percentile(global_vals, 99))
        g_max   = float(np.max(global_vals))
        g_mean  = float(np.mean(global_vals))
    else:
        g_min = g_p1 = g_med = g_p99 = g_max = g_mean = np.nan

    print(f"\n{side_name} GLOBAL (over all valid pixels across files; sampled):")
    print(f"min={g_min:.6f}  p1={g_p1:.6f}  median={g_med:.6f}  p99={g_p99:.6f}  max={g_max:.6f}  mean={g_mean:.6f}")
    if total_pixels > 0:
        print(f"valid pixels: {total_valid:,} / {total_pixels:,}  ({(total_valid/total_pixels*100):.2f}%)")
        print(f"NaN pixels:   {total_nan:,}   ({(total_nan/total_pixels*100):.2f}%)")

    if outliers:
        outliers.sort(reverse=True)
        print("\nTop files with very large max depth (meters):")
        for mx, name in outliers[:10]:
            print(f"  {mx:.3f} m  —  {name}")

# ========== discovery ==========
def find_cam_folders(base: str) -> list:
    """Return all contact_depth_patches dirs under base at any depth."""
    p = Path(base)
    if p.name == "contact_depth_patches" and p.is_dir():
        return [str(p)]
    return sorted(str(q) for q in p.rglob("contact_depth_patches") if q.is_dir())


# ========== per-recording processing ==========
def load_digit_frames_by_idx(folder: str, indices: np.ndarray):
    """Load digit frames at specific recording frame indices (zero-padded filenames)."""
    all_files = sorted(glob(os.path.join(folder, "*.png")),
                       key=lambda p: os.path.basename(p))
    return [Image.open(all_files[i]) for i in indices]


def process_recording(cam_folder: str, cfg):
    extracted_dir = str(Path(cam_folder).parent)
    digit_right_folder = str(Path(extracted_dir) / "digit_right_frames")  # RIGHT
    digit_left_folder = str(Path(extracted_dir) / "digit_left_frames")  # LEFT

    print(f"\n{'='*70}")
    print(f"Recording: {extracted_dir}")

    rgb_left  = load_rgb(cam_folder, "cam_left")
    rgb_right = load_rgb(cam_folder, "cam_right")
    if not rgb_left and not rgb_right:
        print("  No cam images found, skipping.")
        return

    manifest_path = str(Path(cam_folder) / "contact_depth_patches_index.npz")
    if not os.path.exists(manifest_path):
        print("  No contact_depth_patches_index.npz found, skipping.")
        return
    manifest = np.load(manifest_path, allow_pickle=True)
    recording_frame_idx = manifest["recording_frame_idx"]

    digit_left_frames_images = load_digit_frames_by_idx(digit_left_folder, recording_frame_idx)
    digit_right_frames_images = load_digit_frames_by_idx(digit_right_folder, recording_frame_idx)

    FAR_CLIP_M = float(cfg.get("far_clip_m", 10.0))
    left_depths  = [read_depth_png(p, far_clip_m=FAR_CLIP_M) for p in list_depth_files(cam_folder, "cam_left")]
    right_depths = [read_depth_png(p, far_clip_m=FAR_CLIP_M) for p in list_depth_files(cam_folder, "cam_right")]

    print(f"  RGB  L={len(rgb_left)} R={len(rgb_right)}")
    print(f"  DEPTH L={len(left_depths)} R={len(right_depths)}")
    print(f"  DIGIT L(d2)={len(digit_left_frames_images)} R(d1)={len(digit_right_frames_images)}")

    summarize_side("LEFT",  cam_folder, "cam_left",  far_clip_m=FAR_CLIP_M)
    summarize_side("RIGHT", cam_folder, "cam_right", far_clip_m=FAR_CLIP_M)

    L_idx = contact_indices(left_depths,  contact_max_m=cfg.contact_max_m)
    R_idx = contact_indices(right_depths, contact_max_m=cfg.contact_max_m)
    both_idx = sorted(set(L_idx) & set(R_idx))

    print(f"\n  Contact frames (BOTH sensors): {len(both_idx)}  |  L={len(L_idx)}  R={len(R_idx)}  Intersect={len(both_idx)}")

    show_samples(rgb_left, rgb_right,
                 left_depths, right_depths,
                 digit_left_frames_images,
                 digit_right_frames_images,
                 L_idx, R_idx,
                 rotate_cam_180=True, rotate_depth_180=True,
                 flip_x_sides=tuple(cfg.get("flip_x_sides", []) or []),
                 max_show=cfg.get("max_show", 10),
                 require_both=True)


# ========== main ==========
config_path = Path(__file__).parent.parent / "cfg" / "data_visualizer.yaml"
cfg = OmegaConf.load(config_path)

cam_folders = find_cam_folders(cfg.base)
if not cam_folders:
    print(f"No contact_depth_patches directories found under: {cfg.base}")
else:
    print(f"Found {len(cam_folders)} recording(s) under: {cfg.base}")
    for cam_folder in cam_folders:
        process_recording(cam_folder, cfg)
