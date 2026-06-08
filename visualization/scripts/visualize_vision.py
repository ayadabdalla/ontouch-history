# Visualize images from a folder, or segmentation masks overlaid on color frames.
import itertools
import cv2
import os
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf


def load_images_from_folder(folder):
    images = []
    images_paths = []
    for filename in sorted(os.listdir(folder)):
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path):
            img = cv2.imread(img_path)
            if img is not None and img.size > 0 and len(img.shape) == 2:  # single channel
                if img.dtype == np.uint16:
                    img = img.astype(np.float32) / 1000.0
                elif img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif "rsD" in img_path:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img is not None:
                images.append(img)
                images_paths.append(img_path)
    return images, images_paths


def _make_overlay(color: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    mask_bin = (mask > 0).astype(np.uint8)
    if mask_bin.sum() == 0:
        # Mask exists but is entirely empty — red tint + label so it's visible
        color_layer = np.zeros_like(color)
        color_layer[:] = (0, 0, 80)  # dark red tint over whole frame
        out = cv2.addWeighted(color, 1.0, color_layer, alpha, 0)
        return _add_status(out, "EMPTY MASK", color=(0, 0, 255))
    color_layer = np.zeros_like(color)
    color_layer[mask_bin == 1] = (255, 200, 100)  # BGR light-blue tint
    return cv2.addWeighted(color, 1.0, color_layer, alpha, 0)


def _font_scale(img: np.ndarray, base: float = 1.0, reference_h: int = 720) -> float:
    return base * img.shape[0] / reference_h


def _add_status(img: np.ndarray, text: str, color=(0, 255, 255)) -> np.ndarray:
    out = img.copy()
    scale = _font_scale(img, base=1.2)
    margin = int(img.shape[0] * 0.13)
    thickness_bg, thickness_fg = max(1, int(scale * 4)), max(1, int(scale * 1.5))
    cv2.putText(out, text, (10, margin), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness_bg, cv2.LINE_AA)
    cv2.putText(out, text, (10, margin), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness_fg, cv2.LINE_AA)
    return out


def _add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    scale = _font_scale(img, base=0.9)
    margin = int(img.shape[0] * 0.04)
    thickness_bg, thickness_fg = max(1, int(scale * 3)), max(1, int(scale))
    cv2.putText(out, text, (10, margin), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness_bg, cv2.LINE_AA)
    cv2.putText(out, text, (10, margin), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness_fg, cv2.LINE_AA)
    return out


def _find_recordings(base: Path) -> list[Path]:
    """Return all extracted_recording_* dirs found under base (depth 1 and 2).

    Returns [base] if base itself is an extracted_recording_* dir.
    Raises if base does not exist or no recordings are found.
    """
    if not base.exists():
        raise FileNotFoundError(f"base directory does not exist: {base}")
    if base.name.startswith("extracted_"):
        return [base]
    candidates = [
        p for p in [
            *sorted(base.glob("extracted_recording_*")),
            *sorted(base.glob("*/extracted_recording_*")),
        ]
        if p.is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No extracted_recording_* directories found under {base}.\n"
            "Set 'base' to the fruit directory (e.g. .../orange), a session directory "
            "(e.g. .../orange/orange_0), or an extracted recording directory directly."
        )
    return candidates


def setup_segmentation_overlays(base_path, npy_rel_path, color_folders, camera_filter=None, overlay_alpha=0.5):
    """Return (n_frames, generator) for segmentation overlay visualization.

    The generator yields (composite_frame, label) one frame at a time so that
    color images are read from disk on demand rather than preloaded into memory.
    color_folders maps camera name → path relative to base_path.
    """
    base = Path(base_path)
    data = np.load(str(base / npy_rel_path), allow_pickle=True)
    n_frames = len(data)

    all_cameras = list(data[0].keys()) if n_frames else []
    cameras = [camera_filter] if camera_filter else [
        c for c in all_cameras if any(e.get(c) is not None for e in data)
    ]

    if not cameras:
        print("No non-None masks found in segmentation npy.")
        return n_frames, iter([])

    print(f"Cameras to visualize: {cameras}")

    color_paths: dict[str, list[Path]] = {}
    for cam in cameras:
        if cam not in color_folders:
            print(f"Warning: no color_images_folders entry for camera '{cam}', skipping")
            continue
        folder = base / color_folders[cam]
        paths = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
        if not paths:
            print(f"Warning: no color frames found for camera '{cam}' in {folder}")
        color_paths[cam] = paths

    cameras = [c for c in cameras if c in color_paths]

    def _gen():
        for idx, entry in enumerate(data):
            panels = []
            for cam in cameras:
                paths = color_paths[cam]
                if idx >= len(paths):
                    continue
                color = cv2.imread(str(paths[idx]))
                if color is None:
                    continue
                mask = entry.get(cam)
                if mask is None:
                    panel = _add_status(color, "NO MASK", color=(0, 165, 255))  # orange
                else:
                    panel = _make_overlay(color, mask, overlay_alpha)
                panels.append(_add_label(panel, cam))

            if not panels:
                continue

            target_h = panels[0].shape[0]
            resized = []
            for p in panels:
                if p.shape[0] != target_h:
                    p = cv2.resize(p, (int(p.shape[1] * target_h / p.shape[0]), target_h))
                resized.append(p)

            yield np.hstack(resized), f"frame_{idx:06d}"

    return n_frames, _gen()


if __name__ == "__main__":
    cfg = OmegaConf.load(Path(__file__).parent.parent / "cfg" / "data_visualizer.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    recordings = _find_recordings(Path(cfg.base))
    segmentation_npy = OmegaConf.select(cfg, "segmentation_npy", default=None)

    if segmentation_npy:
        color_images_folders = dict(OmegaConf.select(cfg, "color_images_folders") or {})
        camera = OmegaConf.select(cfg, "camera", default=None)
        overlay_alpha = float(OmegaConf.select(cfg, "overlay_alpha", default=0.5))

    iters, n_frames = [], 0
    for recording in recordings:
        if segmentation_npy:
            try:
                n, it = setup_segmentation_overlays(recording, segmentation_npy, color_images_folders, camera, overlay_alpha)
            except FileNotFoundError as e:
                print(f"Skipping {recording}: {e}")
                continue
        else:
            images, images_paths = load_images_from_folder(recording / cfg.images_folder)
            n = len(images)
            it = ((img, os.path.basename(p)) for img, p in zip(images, images_paths))
        if n:
            n_frames += n
            iters.append(it)

    frame_iter = itertools.chain(*iters)

    if not n_frames:
        print("No frames to display.")
        exit(1)

    print(f"Loaded {n_frames} frames from {len(recordings)} recording(s) under {cfg.base}")

    window = "Visualizer"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    sample_partitions = OmegaConf.select(cfg, "sample_partitions", default=False)
    part_size = n_frames // 6
    for i, (img, label) in enumerate(frame_iter):
        if sample_partitions and not (2 * part_size <= i < 3 * part_size or 5 * part_size <= i):
            continue

        print(f"Displaying frame {i + 1}/{n_frames}: {label}")
        display = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()
