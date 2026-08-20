import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

import cv2
import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Interactive click helper
# ──────────────────────────────────────────────────────────────────────────────
Point = tuple[int, int, int]  # (x, y, label)  label: 1=foreground, 0=background


class ClickPrompt:
    """Show an image in a window and collect foreground/background clicks.

    Left-click  → foreground point (label 1, green marker).
    Right-click → background point (label 0, red marker).
    """

    _TITLE_INITIAL  = "L=foreground  R=background  |  Enter = confirm  Q = quit"
    _TITLE_RECOVERY = "Frame {idx}: L=fg  R=bg  Enter=reinit  |  S=skip occluded  Q=stop"

    # marker colours per label
    _COLOR = {1: (0, 255, 0), 0: (0, 0, 255)}  # green / red

    def __init__(self):
        self._points: list[Point] = []
        self._display: np.ndarray | None = None
        self._title: str = ""

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            label = 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            label = 0
        else:
            return
        self._points.append((x, y, label))
        cv2.drawMarker(
            self._display, (x, y), self._COLOR[label],
            markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2,
        )
        cv2.imshow(self._title, self._display)

    def _open(self, frame: np.ndarray, title: str):
        self._points = []
        self._display = frame.copy()
        self._title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, self._on_mouse)
        cv2.imshow(title, self._display)

    def get_points(self, frame: np.ndarray) -> list[Point] | None:
        """Collect ≥1 clicks then Enter. Returns list of (x, y, label) or None if cancelled."""
        self._open(frame, self._TITLE_INITIAL)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return None
            if key in (13, ord(" ")) and self._points:  # Enter or Space, need ≥1 click
                cv2.destroyAllWindows()
                return list(self._points)

    def get_recovery_action(
        self, frame: np.ndarray, frame_idx: int,
    ) -> tuple[str, list[Point]]:
        """
        Recovery prompt for a lost frame. Returns one of:
          ('reinit', [(x,y,label),...]) — ≥1 clicks then Enter: re-initialize tracking
          ('skip',   [])                — S pressed: save empty mask, continue
          ('stop',   [])                — Q pressed: stop and save accumulated masks
        """
        title = self._TITLE_RECOVERY.format(idx=frame_idx)
        self._open(frame, title)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return ("stop", [])
            if key == ord("s"):
                cv2.destroyAllWindows()
                return ("skip", [])
            if key in (13, ord(" ")) and self._points:
                cv2.destroyAllWindows()
                return ("reinit", list(self._points))


# ──────────────────────────────────────────────────────────────────────────────
# Frame loading helpers
# ──────────────────────────────────────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def load_frame_paths(input_path: str) -> list[str]:
    """Return sorted list of frame file paths from a directory or video."""
    p = Path(input_path)
    if p.is_dir():
        paths = sorted(
            str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS
        )
        if not paths:
            raise ValueError(f"No images found in {p}")
        return paths
    if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        return []  # video file — handled via init_state
    raise ValueError(f"Input must be a directory or video file, got: {input_path}")


def read_frame_at(input_path: str, frame_idx: int) -> np.ndarray:
    """Read the frame at frame_idx as a BGR numpy array."""
    p = Path(input_path)
    if p.is_dir():
        paths = load_frame_paths(input_path)
        img = cv2.imread(paths[frame_idx])
        if img is None:
            raise IOError(f"Could not read {paths[frame_idx]}")
        return img
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"Could not read frame {frame_idx} from {p}")
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Offline SAM2 predictor
# ──────────────────────────────────────────────────────────────────────────────
class SAM2OfflinePredictor:
    """
    Wraps SAM2's video predictor for offline (whole-video) inference.

    1. Call `prompt_from_click(first_frame_bgr)` to get a point from the user.
    2. Call `run(input_path, point_xy)` to propagate and collect masks.
    """

    def __init__(self, model_cfg: str, checkpoint: str):
        from sam2.build_sam import build_sam2_video_predictor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = build_sam2_video_predictor(
            model_cfg, checkpoint, device=self.device
        )
        print(f"SAM2 video predictor loaded on {self.device}")

    def prompt_from_clicks(self, frame_bgr: np.ndarray) -> list[Point] | None:
        """Open an interactive window; collect ≥1 clicks. Returns list of (x, y, label) or None."""
        points = ClickPrompt().get_points(frame_bgr)
        if not points:
            print("No points selected — aborting.")
        else:
            fg = sum(1 for p in points if p[2] == 1)
            bg = len(points) - fg
            print(f"Prompt points: {fg} foreground, {bg} background.")
        return points

    def run(
        self,
        input_path: str,
        prompts: list[tuple[int, list[Point]]],
        obj_id: int = 1,
    ) -> dict[int, np.ndarray]:
        """
        Propagate segmentation through the whole video/directory.

        Parameters
        ----------
        prompts : list of (frame_idx, [(x, y, label), ...])
            One or more prompts, each with ≥1 clicks. label=1 foreground,
            label=0 background. Multiple prompts are used when tracking was
            re-initialized at later frames.

        Returns
        -------
        masks : dict[frame_idx -> H×W uint8 binary mask]
        """
        with torch.inference_mode():
            inference_state = self.predictor.init_state(video_path=input_path)
            self.predictor.reset_state(inference_state)

            for frame_idx, pts in prompts:
                self.predictor.add_new_points_or_box(
                    inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    points=np.array([[x, y] for x, y, _ in pts], dtype=np.float32),
                    labels=np.array([lbl for _, _, lbl in pts], dtype=np.int32),
                )

            masks: dict[int, np.ndarray] = {}

            def _collect(gen):
                for out_frame_idx, out_obj_ids, out_mask_logits in gen:
                    for oid, logits in zip(out_obj_ids, out_mask_logits):
                        binary = (torch.sigmoid(logits) > 0.5).cpu().numpy().squeeze().astype(np.uint8)
                        masks[out_frame_idx] = binary

            _collect(self.predictor.propagate_in_video(inference_state))

            min_prompt_frame = min(fi for fi, _ in prompts)
            if min_prompt_frame > 0:
                _collect(self.predictor.propagate_in_video(inference_state, reverse=True))

        return masks


# ──────────────────────────────────────────────────────────────────────────────
# Saving helpers
# ──────────────────────────────────────────────────────────────────────────────
def frame_masks(entry) -> dict:
    """Read one element of a per-frame .npy as a dict.

    Elements may be None (frame never written); a None entry means "nothing
    recorded here", i.e. an empty dict — never a hard error.
    """
    return dict(entry) if isinstance(entry, dict) else {}


def save_masks_npy(masks: dict[int, np.ndarray], npy_dir: str, camera_name: str, n_frames: int):
    """Append/update this camera's masks in segmentation_masks.npy.

    Canonical format
    ----------------
    A numpy array of shape (N,) with dtype=object, where N is the total number
    of frames in the recording.  Each element is a plain Python dict:

        data[t] = {
            "orbbec":  np.ndarray (H, W) uint8  |  None,
            "rs_D435": np.ndarray (H, W) uint8  |  None,
            "rs_D405": np.ndarray (H, W) uint8  |  None,
        }

    Mask pixel values: 0 = background, 1 = foreground (not scaled to 255).
    None means no segmentation was run or available for that camera at that frame.
    Camera keys present in the dict reflect which cameras were segmented; a
    camera that was never run will simply be absent from all dicts.

    Multiple cameras are merged by calling this function once per camera — each
    call adds or overwrites a single key in every per-frame dict.
    """
    os.makedirs(npy_dir, exist_ok=True)
    npy_path = Path(npy_dir) / "segmentation_masks.npy"

    if npy_path.exists():
        existing = np.load(npy_path, allow_pickle=True)
        if existing.ndim == 1 and len(existing) == n_frames:
            frame_dicts = [frame_masks(d) for d in existing]
        else:
            print(f"Warning: existing {npy_path} has incompatible format/length — reinitializing.")
            frame_dicts = [{} for _ in range(n_frames)]
    else:
        frame_dicts = [{} for _ in range(n_frames)]

    for frame_idx in range(n_frames):
        frame_dicts[frame_idx][camera_name] = masks.get(frame_idx)

    np.save(npy_path, np.array(frame_dicts, dtype=object))
    print(f"Saved masks for '{camera_name}' ({len(masks)}/{n_frames} frames) → {npy_path}")



def save_points_npy(prompts: list[tuple[int, list[Point]]], npy_dir: str, camera_name: str, n_frames: int) -> None:
    """Save prompt points to segmentation_points/segmentation_points.npy.

    Mirrors the online recording format: (N,) object array of per-frame dicts,
    {camera_name: [(x, y), ...]}.  Each frame gets the points from the most
    recent prompt at or before that frame; frames before the first prompt get [].
    Multiple cameras are merged by calling this function once per camera.
    """
    points_dir = Path(npy_dir).parent / "segmentation_points"
    os.makedirs(points_dir, exist_ok=True)
    npy_path = points_dir / "segmentation_points.npy"

    if npy_path.exists():
        existing = np.load(npy_path, allow_pickle=True)
        if existing.ndim == 1 and len(existing) == n_frames:
            frame_dicts = [frame_masks(d) for d in existing]
        else:
            print(f"Warning: existing {npy_path} has incompatible format/length — reinitializing.")
            frame_dicts = [{} for _ in range(n_frames)]
    else:
        frame_dicts = [{} for _ in range(n_frames)]

    sorted_prompts = sorted(prompts, key=lambda p: p[0])
    for i, (frame_idx, pts) in enumerate(sorted_prompts):
        end = sorted_prompts[i + 1][0] if i + 1 < len(sorted_prompts) else n_frames
        xy = [(x, y) for x, y, _ in pts]
        for f in range(frame_idx, end):
            frame_dicts[f][camera_name] = xy
    if sorted_prompts:
        for f in range(sorted_prompts[0][0]):
            frame_dicts[f][camera_name] = []

    np.save(str(npy_path), np.array(frame_dicts, dtype=object))
    print(f"Saved points for '{camera_name}' ({len(sorted_prompts)} prompt(s)) → {npy_path}")


def save_masks(masks: dict[int, np.ndarray], frame_paths: list[str], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for idx, mask in sorted(masks.items()):
        stem = Path(frame_paths[idx]).stem if frame_paths else f"frame_{idx:06d}"
        cv2.imwrite(os.path.join(output_dir, f"{stem}_mask.png"), mask * 255)
    print(f"Saved {len(masks)} masks to {output_dir}")


def save_overlays(masks: dict[int, np.ndarray], frame_paths: list[str], output_dir: str):
    overlay_dir = os.path.join(output_dir, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)
    color = (255, 200, 100)  # BGR light-blue
    for idx, mask in sorted(masks.items()):
        if not frame_paths:
            break
        frame = cv2.imread(frame_paths[idx])
        if frame is None:
            continue
        color_layer = np.zeros_like(frame)
        for c in range(3):
            color_layer[:, :, c] = np.where(mask > 0, color[c], 0)
        overlay = cv2.addWeighted(frame, 1.0, color_layer, 0.5, 0)
        stem = Path(frame_paths[idx]).stem
        cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.png"), overlay)
    print(f"Saved overlays to {overlay_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# Loss detection
# ──────────────────────────────────────────────────────────────────────────────
def detect_lost_frames(
    masks: dict[int, np.ndarray],
    n_frames: int,
    min_area: int,
) -> list[int]:
    """Return frame indices where the mask area is at or below min_area (object lost).

    Set min_area=-1 to disable loss detection entirely.
    Set min_area=0 to flag only completely empty masks (area == 0).
    """
    if min_area < 0:
        return []
    return [
        i for i in range(n_frames)
        if masks.get(i) is None or int(masks[i].sum()) <= min_area
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Run discovery
# ──────────────────────────────────────────────────────────────────────────────
def discover_single(cfg) -> list[dict]:
    """Build a single run dict from cfg.single_recording / cfg.output."""
    input_path = str(cfg.single_recording)
    output_path = str(OmegaConf.select(cfg, "output", default=str(Path(input_path).parent / "masks")))
    return [{
        "input":        input_path,
        "output":       output_path,
        "npy_dir":      output_path,
        "camera_name":  str(OmegaConf.select(cfg, "camera_name", default="default")),
        "prompt_frame": int(OmegaConf.select(cfg, "prompt_frame", default=0)),
        "point":        OmegaConf.select(cfg, "point", default=None),
        "label":        Path(input_path).name,
    }]


def discover_recordings(cfg, overwrite=False) -> list[dict]:
    """
    Traverse the filesystem under ``cfg.input_base`` to build a flat list of
    segmentation runs.

    Layout expected on disk::

        {input_base}/{type}/{type}_{n}/extracted_recording_{ts}/{camera.dir}

    For each (object-type, instance, recording, camera) combination where the
    input directory exists and has not already been processed (output absent),
    a run dict is appended::

        {
          "input":        str path to colour-image directory,
          "output":       str path where masks will be saved,
          "camera_name":  str key written into segmentation_masks.npy,
          "prompt_frame": int,
          "point":        [x, y] or None,
          "label":        human-readable "{type}/{instance}/{recording}/{camera}",
        }

    ``overwrite`` may be:
      False                 — skip runs whose output already exists (default)
      True                  — re-run everything
      list[str]             — re-run only the listed camera names (e.g. ["rs_D405"])
    """
    input_base = Path(cfg.input_base)
    output_subdir: str = OmegaConf.select(cfg, "output_subdir", default="segmentation_masks/sam2_output")
    cameras = cfg.cameras  # list of {name, dir}

    # Build (obj_dir, allowed_instances) pairs from the objects list.
    # Each entry in cfg.objects is a dict with keys: name, instances (optional).
    if OmegaConf.select(cfg, "objects") is None:
        obj_entries = [(p, None) for p in sorted(input_base.iterdir()) if p.is_dir()]
    else:
        obj_entries = []
        for obj in cfg.objects:
            obj_name = str(obj.name)
            inst = OmegaConf.select(obj, "instances", default=None)
            allowed = list(inst) if inst is not None else None
            obj_entries.append((input_base / obj_name, allowed))

    runs: list[dict] = []
    for obj_dir, allowed_instances in obj_entries:
        if not obj_dir.is_dir():
            print(f"WARNING: object dir not found, skipping: {obj_dir}")
            continue
        obj_type = obj_dir.name

        instance_dirs = sorted(
            p for p in obj_dir.iterdir()
            if p.is_dir()
            and p.name.startswith(f"{obj_type}_")
            and (allowed_instances is None or p.name in allowed_instances)
        )
        for inst_dir in instance_dirs:
            recording_dirs = sorted(
                p for p in inst_dir.iterdir()
                if p.is_dir() and p.name.startswith("extracted_recording_")
            )
            for rec_dir in recording_dirs:
                for cam in cameras:
                    input_path = rec_dir / cam.dir
                    masks_dir = rec_dir / output_subdir / cam.name
                    npy_dir   = rec_dir / Path(output_subdir).parent
                    label = f"{obj_type}/{inst_dir.name}/{rec_dir.name}/{cam.name}"

                    if not input_path.is_dir():
                        print(f"SKIP (no input): {label}")
                        continue

                    cam_overwrite = (
                        overwrite if isinstance(overwrite, bool)
                        else cam.name in list(overwrite)
                    )
                    if not cam_overwrite:
                        # Consider done only if the offline output directory exists —
                        # not the npy key, which may have been populated by the online
                        # collection script and should be overwritten by offline runs.
                        cam_done = masks_dir.is_dir() and any(masks_dir.iterdir())
                        if cam_done:
                            print(f"SKIP (already done): {label}")
                            continue

                    runs.append({
                        "input": str(input_path),
                        "output": str(masks_dir),
                        "npy_dir": str(npy_dir),
                        "camera_name": cam.name,
                        "prompt_frame": int(OmegaConf.select(cfg, "prompt_frame", default=0)),
                        "point": OmegaConf.select(cfg, "point", default=None),
                        "label": label,
                    })

    return runs


# ──────────────────────────────────────────────────────────────────────────────
# Recovery action
# ──────────────────────────────────────────────────────────────────────────────
def get_recovery_action(
    frame_bgr: np.ndarray, frame_idx: int, on_loss: str, clicker: "ClickPrompt",
) -> tuple[str, list[Point]]:
    """
    Determine the recovery action for a lost frame.

    on_loss='skip'        → always return ('skip', []) without interaction
    on_loss='stop'        → always return ('stop', []) without interaction
    on_loss='interactive' → display the lost frame and collect clicks:
        Enter/Space + ≥1 click → ('reinit', [(x,y,label),...])
        'S'                    → ('skip',   [])
        'Q'                    → ('stop',   [])
    """
    if on_loss == "skip":
        print(f"Frame {frame_idx}: lost — auto-skipping (empty mask).")
        return ("skip", [])

    if on_loss == "stop":
        print(f"Frame {frame_idx}: lost — stopping (on_loss=stop).")
        return ("stop", [])

    # interactive
    return clicker.get_recovery_action(frame_bgr, frame_idx)


# ──────────────────────────────────────────────────────────────────────────────
# Single-run segmentation loop (extracted for reuse)
# ──────────────────────────────────────────────────────────────────────────────
def run_single(predictor: "SAM2OfflinePredictor", run: dict, loss_threshold: int, save_overlays_flag: bool, on_loss: str = "interactive"):
    input_path: str = run["input"]
    output_path: str = run["output"]
    camera_name: str = run["camera_name"]
    prompt_frame: int = run["prompt_frame"]

    if run["point"] is not None:
        initial_points = [(*run["point"], 1)]
        print(f"Using provided point: {initial_points[0][:2]} (foreground)")
    else:
        prompt_frame_bgr = read_frame_at(input_path, prompt_frame)
        initial_points = predictor.prompt_from_clicks(prompt_frame_bgr)
        if not initial_points:
            print("No points selected — skipping this run.")
            return

    frame_paths = load_frame_paths(input_path) if Path(input_path).is_dir() else []
    prompts: list[tuple[int, list[Point]]] = [(prompt_frame, initial_points)]
    accumulated_masks: dict[int, np.ndarray] = {}
    segment_start = 0

    while True:
        print(f"\nRunning SAM2 with {len(prompts)} prompt(s)…")
        masks = predictor.run(input_path, prompts)

        n_frames = len(frame_paths) if frame_paths else (max(masks.keys()) + 1 if masks else 0)
        lost = detect_lost_frames(masks, n_frames, loss_threshold)
        new_lost = [f for f in lost if f > segment_start]

        if not new_lost:
            accumulated_masks.update({k: v for k, v in masks.items() if k >= segment_start})
            print(f"Tracking complete — {len(accumulated_masks)} total mask(s) accumulated.")
            break

        clicker = ClickPrompt()
        last_good_end = segment_start
        rerun = False
        done = False

        for first_lost in new_lost:
            accumulated_masks.update(
                {k: v for k, v in masks.items() if last_good_end <= k < first_lost}
            )

            lost_frame = read_frame_at(input_path, first_lost).copy()
            action, points = get_recovery_action(lost_frame, first_lost, on_loss, clicker)

            if action == "stop":
                empty = np.zeros_like(next(iter(masks.values())))
                for i in range(first_lost, n_frames):
                    accumulated_masks[i] = empty
                print(f"Stopped at frame {first_lost} — "
                      f"{n_frames - first_lost} remaining frame(s) saved as empty masks.")
                done = True
                break
            elif action == "skip":
                empty = np.zeros_like(next(iter(masks.values())))
                accumulated_masks[first_lost] = empty
                last_good_end = first_lost + 1
                print(f"Skipped frame {first_lost} (empty mask saved).")
            elif action == "reinit":
                prompts.append((first_lost, points))
                segment_start = first_lost
                print(f"Re-initializing from frame {first_lost} with {len(points)} point(s).")
                rerun = True
                break

        if done:
            break
        if not rerun:
            accumulated_masks.update({k: v for k, v in masks.items() if k >= last_good_end})
            print(f"All lost frames skipped — {len(accumulated_masks)} mask(s) total.")
            break

    n_frames = len(frame_paths) if frame_paths else (max(accumulated_masks.keys()) + 1 if accumulated_masks else 0)
    save_masks(accumulated_masks, frame_paths, output_path)
    if save_overlays_flag and frame_paths:
        save_overlays(accumulated_masks, frame_paths, output_path)
    if accumulated_masks:
        save_masks_npy(accumulated_masks, run["npy_dir"], camera_name, n_frames)
        save_points_npy(prompts, run["npy_dir"], camera_name, n_frames)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    cfg_path = Path(__file__).parent.parent / "cfg" / "run_sam2_offline.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    loss_threshold: int = OmegaConf.select(cfg, "loss_threshold", default=0)
    save_overlays_flag: bool = bool(OmegaConf.select(cfg, "save_overlays", default=True))
    on_loss: str = OmegaConf.select(cfg, "on_loss", default="interactive")
    overwrite = OmegaConf.select(cfg, "overwrite", default=False)
    if not isinstance(overwrite, bool):
        overwrite = list(overwrite)

    runs = discover_single(cfg) if OmegaConf.select(cfg, "single_recording") else discover_recordings(cfg, overwrite=overwrite)
    if not runs:
        print("No valid runs discovered — check input_base and objects in the config.")
        sys.exit(1)

    print(f"\nDiscovered {len(runs)} run(s):")
    for i, r in enumerate(runs):
        print(f"  [{i+1:3d}] {r['label']}")

    predictor = SAM2OfflinePredictor(model_cfg=cfg.config, checkpoint=cfg.checkpoint)

    for run_idx, run in enumerate(runs):
        print(f"\n{'='*60}")
        print(f"Run {run_idx + 1}/{len(runs)}: {run['label']}")
        print(f"  Input:  {run['input']}")
        print(f"  Output: {run['output']}")
        print(f"{'='*60}")
        run_single(predictor, run, loss_threshold, save_overlays_flag, on_loss)


if __name__ == "__main__":
    main()
