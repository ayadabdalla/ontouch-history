from __future__ import annotations
from omegaconf import OmegaConf

import numpy as np
import torch
import cv2
#create empty cv2 window to avoid errors on some platforms
cv2.namedWindow("Render (RGB)  |  Depth (Turbo)  |  Digit diff  |  Digit (signal)  |  Digit BG (ref)", cv2.WINDOW_NORMAL)

# make sure this import matches where you saved the dataset class
from touch.dataset.d2t_dataset import D2TDataset, _rotate_180_np
from pathlib import Path

def tensor_to_bgr_depth(x: torch.Tensor) -> np.ndarray:
    """
    Convert depth tensor [1,H,W] or [3,H,W] in [0,1] to BGR uint8 for display.
    - If 1-channel: use TURBO colormap (as in your viewer).
    - If 3-channel: assume RGB, convert to BGR.
    """
    x = x.detach().cpu()
    if x.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(x.shape)}")
    C = x.shape[0]
    if C == 1:
        img8 = (x.squeeze(0).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        bgr = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
        return bgr
    elif C == 3:
        rgb = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("Depth tensor must be 1 or 3 channels.")


def tensor_to_bgr_rgb(x: torch.Tensor) -> np.ndarray:
    """
    Convert RGB tensor [3,H,W] in [0,1] to BGR uint8 for display.
    """
    x = x.detach().cpu().clamp(0, 1)
    rgb = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def tensor_to_gray_bgr(x: torch.Tensor) -> np.ndarray:
    """
    Convert RGB tensor [3,H,W] in [0,1] to grayscale BGR uint8 for display.
    """
    x = x.detach().cpu().clamp(0, 1)
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype)
    gray = (x * weights[:, None, None]).sum(dim=0)
    gray8 = (gray * 255).round().to(torch.uint8).numpy()
    return cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    """
    Place the label *below* the image (not overlayed).
    Creates a new image with an extra band for the text.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.3
    thickness = 1
    pad_v = 10  # Vertical padding
    pad_h = 20  # Increased horizontal padding

    # Calculate text height dynamically based on the number of lines
    lines = text.split("\n")
    (_, th), _ = cv2.getTextSize("A", font, scale, thickness)  # Get height of one line
    text_height = len(lines) * (th + pad_v) + pad_v  # Total height for all lines

    # Create white (or black) background for text band
    _, W = img.shape[:2]
    band = np.full((text_height, W, 3), 255, dtype=np.uint8)  # white band

    # Render each line of text
    text_y = pad_v
    for line in lines:
        # Ensure text fits within the band width
        text_width = cv2.getTextSize(line, font, scale, thickness)[0][0]
        text_x = max(pad_h, (W - text_width) // 2)
        cv2.putText(band, line, (text_x, text_y), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
        text_y += th + pad_v  # Move to the next line

    # Stack image on top of the text band
    out = np.vstack([img, band])
    return out

def preprocess_display_data(ds: D2TDataset, sample_index: int):
    x, y, meta = ds[sample_index]

    # depth unchanged
    depth_bgr = tensor_to_bgr_depth(x)

    # rendered RGB patch (sibling of the depth PNG), same rot180 as the depth
    rgb_render_path = str(meta["depth_path"]).replace("_depth.png", ".png")
    render_bgr = cv2.imread(rgb_render_path)
    render_bgr = _rotate_180_np(render_bgr) if render_bgr is not None else None

    # background reference (fixed, from cache)
    y_bg = meta.get("background")

    # 2) difference, 3) raw signal, 4) reference BG
    # signed diff: no abs — map [-1,+1] -> [0,255] with 0-change = 127
    if y_bg is not None:
        _y_bg = y_bg
        if y.shape[-2:] != _y_bg.shape[-2:]:
            _y_bg = torch.from_numpy(
                cv2.resize(_y_bg.permute(1, 2, 0).numpy(), (y.shape[2], y.shape[1]),
                           interpolation=cv2.INTER_LINEAR)
            ).permute(2, 0, 1)
        signed = y - _y_bg.to(y.device, dtype=y.dtype)   # signed diff [3,H,W]
    else:
        signed = y
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=signed.dtype)
    gray_signed = (signed * weights[:, None, None]).sum(dim=0)  # [H,W], range ~[-1,+1]
    gray8 = ((gray_signed * 0.5 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    clahe = cv2.createCLAHE(clipLimit=24.0, tileGridSize=(4, 4))
    gray8 = clahe.apply(gray8)
    # gamma < 1 brightens midtones; stretch to full range first
    gray8 = cv2.normalize(gray8, None, 0, 255, cv2.NORM_MINMAX)
    lut = (np.power(np.arange(256) / 255.0, 0.5) * 255).astype(np.uint8)
    gray8 = lut[gray8]
    diff_bgr = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)    # 2nd (signed grayscale, bg=127)
    signal_bgr = tensor_to_bgr_rgb(y)                     # 3rd
    bg_bgr     = tensor_to_bgr_rgb(y_bg) if y_bg is not None else np.zeros_like(signal_bgr)  # 4th

    # match sizes across tiles
    H = min(depth_bgr.shape[0], diff_bgr.shape[0], signal_bgr.shape[0], bg_bgr.shape[0])
    W = min(depth_bgr.shape[1], diff_bgr.shape[1], signal_bgr.shape[1], bg_bgr.shape[1])
    depth_bgr  = cv2.resize(depth_bgr,  (W, H), interpolation=cv2.INTER_AREA)
    diff_bgr   = cv2.resize(diff_bgr,   (W, H), interpolation=cv2.INTER_AREA)
    signal_bgr = cv2.resize(signal_bgr, (W, H), interpolation=cv2.INTER_AREA)
    bg_bgr     = cv2.resize(bg_bgr,     (W, H), interpolation=cv2.INTER_AREA)
    if render_bgr is not None:
        render_bgr = cv2.resize(render_bgr, (W, H), interpolation=cv2.INTER_AREA)

    # labels: 1) render, 2) Depth, 3) Δ, 4) signal, 5) reference background
    lo, hi = float(meta["lo"]), float(meta["hi"])
    depth_bgr  = put_label(depth_bgr,  f"Depth {lo*1000:.0f}-{hi*1000:.0f}mm  |  side={meta['side']}  frame={meta['frame_idx']}")
    diff_bgr   = put_label(diff_bgr,   "Digit (abs diff)")
    signal_bgr = put_label(signal_bgr, f"Digit (signal)")
    bg_bgr     = put_label(bg_bgr,     "Digit BG (ref)" if y_bg is not None else "Digit BG (ref missing)")

    tiles = [depth_bgr, diff_bgr, signal_bgr, bg_bgr]
    if render_bgr is not None:
        tiles.insert(0, put_label(render_bgr, "Render (RGB)"))
    panel = cv2.hconcat(tiles)
    # add all metadata as text below the panel
    meta_texts = [f"{k}: {v}" for k, v in meta.items() if k not in ['background']]
    meta_text = "\n".join(meta_texts)
    panel = put_label(panel, meta_text)
    return panel


def online_view(ds: D2TDataset, max_show: int = 24) -> None:

    print(f"[viewer] dataset size: {len(ds)}")
    indices = list(range(len(ds)))
    # random.shuffle(indices)
    shown = 0

    for i in indices:

        panel = preprocess_display_data(ds, i)
        cv2.imshow("Render (RGB)  |  Depth (Turbo)  |  Digit diff  |  Digit (signal)  |  Digit BG (ref)", panel)
        key = cv2.waitKey(0)
        if key == 27:  # ESC
            break

        shown += 1
        if shown >= max_show:
            break

    cv2.destroyAllWindows()


def main():
    config_path = Path(__file__).parent.parent / "cfg" / "data_visualizer.yaml"
    args = OmegaConf.load(config_path)
    bases = args.get("bases", None)
    source = [str(b) for b in bases] if bases else args.base
    ds = D2TDataset(
        source=source,
        contact_threshold=args.contact_threshold,
        contact_window=args.contact_window,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        subtract_background=args.subtract_background,
        bg_frame=args.bg_frame,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.resize),
    )

    online_view(ds, max_show=args.max_show)


if __name__ == "__main__":
    main()
