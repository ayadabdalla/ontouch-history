"""
Runs SAM3 video segmentation offline across multiple objects, instances, and
cameras by traversing a standard directory layout.

Directory layout expected on disk::

    {input_base}/{type}/{type}_{n}/extracted_recording_{ts}/{camera.dir}

For each (object-type, instance, recording, camera) combination the script
discovers valid input directories and runs SAM3 segmentation, writing outputs
alongside the source recordings::

    {input_base}/{type}/{type}_{n}/extracted_recording_{ts}/{output_subdir}/{camera.name}/

Loss recovery
-------------
When the tracked object is lost (mask area at or below ``loss_threshold``
pixels), the behaviour depends on ``on_loss``:

  interactive (default)
    The first lost frame is displayed. The user types a new text prompt in the
    terminal to re-initialize tracking, 'S' to skip the frame with an empty
    mask, or 'Q' to stop and save what has been accumulated so far. SAM3 is
    re-run with all prompts accumulated to that point. This repeats until no
    lost frames remain or the user stops.

  skip
    Lost frames are filled with empty masks automatically and processing
    continues. No user interaction required.

  stop
    Processing stops at the first lost frame. All remaining frames are saved
    as empty masks. No user interaction required.

Config is loaded from config/run_sam3_offline.yaml (next to this script).
Any field can be overridden on the command line with key=value syntax:

    python run_sam3_offline.py text_prompt="strawberry"
    python run_sam3_offline.py on_loss=skip
    python run_sam3_offline.py objects=[orange,banana]
"""

import os
import sys
import traceback
from pathlib import Path

from omegaconf import OmegaConf

import cv2
import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Frame loading helpers
# ──────────────────────────────────────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def load_frame_paths(input_path: str) -> list[str]:
    """Return sorted list of frame file paths from a directory."""
    p = Path(input_path)
    if p.is_dir():
        paths = sorted(
            str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS
        )
        if not paths:
            raise ValueError(f"No images found in {p}")
        return paths
    raise ValueError(f"SAM3 requires a directory of images, got: {input_path}")


def read_frame_at(input_path: str, frame_idx: int) -> np.ndarray:
    """Read the frame at frame_idx as a BGR numpy array."""
    paths = load_frame_paths(input_path)
    img = cv2.imread(paths[frame_idx])
    if img is None:
        raise IOError(f"Could not read {paths[frame_idx]}")
    return img


# ──────────────────────────────────────────────────────────────────────────────
# Offline SAM3 predictor
# ──────────────────────────────────────────────────────────────────────────────
class SAM3OfflinePredictor:
    """
    Wraps SAM3's video predictor for offline (whole-video) inference.

    Call `run(frames_dir, prompts)` to propagate and collect masks.
    `prompts` is a list of (frame_idx, text_prompt) pairs — multiple entries
    are used when tracking is re-initialized at later frames.
    """

    def __init__(self):
        from sam3.model_builder import build_sam3_video_predictor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = build_sam3_video_predictor()
        print(f"SAM3 video predictor loaded on {self.device}")

    def run(
        self,
        frames_dir: str,
        prompts: list[tuple[int, str]],
    ) -> dict[int, np.ndarray]:
        """
        Propagate segmentation through the whole directory of frames.

        Parameters
        ----------
        prompts : list of (frame_idx, text_prompt)
            One or more (frame, text) pairs. Multiple prompts support
            re-initialization at later frames when tracking is lost.

        Returns
        -------
        masks : dict[frame_idx -> H×W uint8 binary mask]
        """
        response = self.predictor.handle_request(
            request=dict(type="start_session", resource_path=frames_dir)
        )
        session_id = response["session_id"]
        try:
            for frame_idx, text in prompts:
                self.predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=frame_idx,
                        text=text,
                    )
                )
            masks: dict[int, np.ndarray] = {}
            for resp in self.predictor.handle_stream_request(
                request=dict(type="propagate_in_video", session_id=session_id)
            ):
                fi = resp["frame_index"]
                outputs = resp.get("outputs", {})
                out_masks = outputs.get("out_binary_masks", [])
                if len(out_masks) > 0:
                    mask = np.asarray(out_masks[0], dtype=np.uint8).squeeze()
                    if mask.ndim == 2:
                        masks[fi] = mask
        finally:
            self.predictor.handle_request(
                request=dict(type="close_session", session_id=session_id)
            )
        return masks


# ──────────────────────────────────────────────────────────────────────────────
# Saving helpers
# ──────────────────────────────────────────────────────────────────────────────
def is_empty_mask(mask) -> bool:
    """A missing mask and an all-zero mask both mean "nothing segmented here"."""
    return mask is None or not np.any(mask)


def frame_masks(entry) -> dict:
    """Read one element of segmentation_masks.npy as a per-frame dict.

    Elements may be None (frame never written, or a file cleared wholesale);
    a None entry is semantically "nothing segmented here", i.e. an empty dict.
    """
    return dict(entry) if isinstance(entry, dict) else {}


def save_masks_npy(masks: dict[int, np.ndarray], npy_dir: str, camera_name: str, n_frames: int, empty_only: bool = False):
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
        if frame_idx in masks:
            frame_dicts[frame_idx][camera_name] = masks[frame_idx]
        elif not empty_only:
            frame_dicts[frame_idx][camera_name] = None

    np.save(npy_path, np.array(frame_dicts, dtype=object))
    print(f"Saved masks for '{camera_name}' ({len(masks)}/{n_frames} frames) → {npy_path}")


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
def discover_recordings(cfg, overwrite=False) -> list[dict]:
    """
    Traverse the filesystem under ``cfg.input_base`` to build a flat list of
    segmentation runs.

    Layout expected on disk::

        {input_base}/{type}/{type}_{n}/extracted_recording_{ts}/{camera.dir}

    For each (object-type, instance, recording, camera) combination where the
    input directory exists a run dict is appended::

        {
          "input":        str path to colour-image directory,
          "output":       str path where mask PNGs will be saved,
          "npy_dir":      str path where segmentation_masks.npy will be saved,
          "camera_name":  str key written into segmentation_masks.npy,
          "prompt_frame": int,
          "text_prompt":  str or None,
          "label":        human-readable "{type}/{instance}/{recording}/{camera}",
        }

    ``overwrite`` may be:
      False                 — skip runs whose output already exists (default)
      True                  — re-run everything
      list[str]             — re-run only the listed camera names (e.g. ["orbbec"])

    ``cfg.objects`` is a list of ``{name, prompt}`` dicts. When null, all
    subdirectories of ``input_base`` are visited and ``cfg.text_prompt`` is
    used as the prompt (null → interactive per run).
    """
    input_base = Path(cfg.input_base)
    output_subdir: str = OmegaConf.select(cfg, "output_subdir", default="segmentation_masks/sam3_output")
    cameras = cfg.cameras  # list of {name, dir}

    # Build (path, prompt) pairs for each object type to visit.
    objects_cfg = OmegaConf.select(cfg, "objects", default=None)
    if objects_cfg is None:
        # Scan all subdirectories; fall back to the global text_prompt.
        global_prompt = OmegaConf.select(cfg, "text_prompt", default=None)
        obj_entries = [
            (p, global_prompt, set(), None) for p in sorted(input_base.iterdir()) if p.is_dir()
        ]
    else:
        obj_entries = []
        for obj in objects_cfg:
            skip_raw = OmegaConf.select(obj, "skip_instances", default=None)
            skip_set: set = set(skip_raw) if skip_raw else set()
            inst_raw = OmegaConf.select(obj, "instances", default=None)
            allowed: set | None = set(inst_raw) if inst_raw is not None else None
            obj_entries.append((input_base / obj.name, obj.prompt, skip_set, allowed))

    runs: list[dict] = []
    for obj_dir, obj_prompt, skip_instances, allowed_instances in obj_entries:
        if not obj_dir.is_dir():
            print(f"WARNING: object dir not found, skipping: {obj_dir}")
            continue
        obj_type = obj_dir.name

        # Each instance dir is named "{type}_{n}"
        instance_dirs = sorted(
            p for p in obj_dir.iterdir()
            if p.is_dir() and p.name.startswith(f"{obj_type}_")
            and (allowed_instances is None or p.name in allowed_instances)
        )
        for inst_dir in instance_dirs:
            inst_suffix = inst_dir.name[len(obj_type) + 1:]  # "3" from "berry_3"
            try:
                inst_num = int(inst_suffix)
            except ValueError:
                inst_num = None
            if inst_dir.name in skip_instances or inst_suffix in skip_instances or inst_num in skip_instances:
                print(f"SKIP (skip_instances): {obj_type}/{inst_dir.name}")
                continue

            # Each instance has one or more extracted_recording_* subdirectories.
            recording_dirs = sorted(
                p for p in inst_dir.iterdir()
                if p.is_dir() and p.name.startswith("extracted_recording_")
            )
            for rec_dir in recording_dirs:
                for cam in cameras:
                    input_path = rec_dir / cam.dir
                    # PNG masks go in a per-camera subdirectory; npy is one level above.
                    masks_dir = rec_dir / output_subdir / cam.name
                    npy_dir   = rec_dir / Path(output_subdir).parent
                    label = f"{obj_type}/{inst_dir.name}/{rec_dir.name}/{cam.name}"

                    if not input_path.is_dir():
                        print(f"SKIP (no input): {label}")
                        continue

                    if overwrite == "empty":
                        _npy = npy_dir / "segmentation_masks.npy"
                        if _npy.exists():
                            _data = np.load(_npy, allow_pickle=True)
                            cam_overwrite = any(
                                is_empty_mask(frame_masks(d).get(cam.name))
                                for d in _data
                            )
                        else:
                            cam_overwrite = True
                    else:
                        cam_overwrite = (
                            overwrite if isinstance(overwrite, bool)
                            else cam.name in list(overwrite)
                        )
                    if not cam_overwrite:
                        cam_done = masks_dir.is_dir() and any(masks_dir.iterdir())
                        if cam_done:
                            print(f"SKIP (already done): {label}")
                            continue

                    runs.append({
                        "input":        str(input_path),
                        "output":       str(masks_dir),
                        "npy_dir":      str(npy_dir),
                        "camera_name":  cam.name,
                        "prompt_frame": int(OmegaConf.select(cfg, "prompt_frame", default=0)),
                        "text_prompt":  obj_prompt,
                        "label":        label,
                    })

    return runs


# ──────────────────────────────────────────────────────────────────────────────
# Recovery action
# ──────────────────────────────────────────────────────────────────────────────
def get_recovery_action(
    frame_bgr: np.ndarray, frame_idx: int, on_loss: str,
) -> tuple[str, str]:
    """
    Determine the recovery action for a lost frame.

    on_loss='skip'        → always return ('skip', '') without interaction
    on_loss='stop'        → always return ('stop', '') without interaction
    on_loss='interactive' → display the lost frame, ask the user:
        new text → ('reinit', text)
        'S'      → ('skip',   '')
        'Q'      → ('stop',   '')
    """
    if on_loss == "skip":
        print(f"Frame {frame_idx}: lost — auto-skipping (empty mask).")
        return ("skip", "")

    if on_loss == "stop":
        print(f"Frame {frame_idx}: lost — stopping (on_loss=stop).")
        return ("stop", "")

    # interactive
    title = f"Frame {frame_idx}: Lost — type new prompt in terminal  |  Q=stop  S=skip"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, frame_bgr)
    cv2.waitKey(1)  # ensure window renders before blocking on input()

    print(f"\nFrame {frame_idx}: object tracking lost.")
    print("  Enter a new text prompt to re-initialize (e.g. 'red strawberry').")
    print("  Enter 'S' to skip this frame (empty mask saved).")
    print("  Enter 'Q' to stop and save all accumulated masks.")
    raw = input("  Prompt / S / Q: ").strip()
    cv2.destroyAllWindows()

    if raw.lower() == "q":
        return ("stop", "")
    if raw.lower() == "s":
        return ("skip", "")
    return ("reinit", raw)


# ──────────────────────────────────────────────────────────────────────────────
# Single-run segmentation loop
# ──────────────────────────────────────────────────────────────────────────────
def run_single(
    predictor: SAM3OfflinePredictor,
    run: dict,
    loss_threshold: int,
    save_overlays_flag: bool,
    on_loss: str,
    empty_only: bool = False,
):
    input_path: str  = run["input"]
    output_path: str = run["output"]
    camera_name: str = run["camera_name"]
    prompt_frame: int = run["prompt_frame"]

    # Resolve the initial text prompt ─────────────────────────────────────────
    if run["text_prompt"] is not None:
        initial_text: str = run["text_prompt"]
        print(f"Using text prompt: '{initial_text}'")
    elif on_loss == "interactive":
        prompt_frame_bgr = read_frame_at(input_path, prompt_frame)
        cv2.namedWindow("Prompt frame — type prompt in terminal", cv2.WINDOW_NORMAL)
        cv2.imshow("Prompt frame — type prompt in terminal", prompt_frame_bgr)
        cv2.waitKey(1)
        initial_text = input(f"Text prompt for {run['label']}: ").strip()
        cv2.destroyAllWindows()
        if not initial_text:
            print("No text prompt provided — skipping this run.")
            return
    else:
        print(f"text_prompt is null but on_loss={on_loss} — skipping this run.")
        return

    frame_paths = load_frame_paths(input_path)
    prompts: list[tuple[int, str]] = [(prompt_frame, initial_text)]
    accumulated_masks: dict[int, np.ndarray] = {}
    segment_start = 0

    while True:
        print(f"\nRunning SAM3 with {len(prompts)} prompt(s)…")
        masks = predictor.run(input_path, prompts)

        n_frames = len(frame_paths)

        # If the most recently added prompt frame itself produced no mask, the
        # object wasn't visible there. Advance to the first frame in the result
        # that does have a mask and re-run with the updated prompt frame.
        last_prompt_idx, last_prompt_text = prompts[-1]
        if masks.get(last_prompt_idx) is None or int(masks[last_prompt_idx].sum()) <= max(loss_threshold, 0):
            next_valid = next(
                (i for i in range(last_prompt_idx + 1, n_frames)
                 if masks.get(i) is not None and int(masks[i].sum()) > max(loss_threshold, 0)),
                None,
            )
            if next_valid is None:
                print(f"  Prompt at frame {last_prompt_idx}: no mask found anywhere in sequence — skipping run.")
                return
            print(f"  Prompt at frame {last_prompt_idx}: no mask — retrying with prompt at frame {next_valid}.")
            prompts[-1] = (next_valid, last_prompt_text)
            segment_start = next_valid
            continue

        lost = detect_lost_frames(masks, n_frames, loss_threshold)
        new_lost = [f for f in lost if f > segment_start]

        if not new_lost:
            accumulated_masks.update({k: v for k, v in masks.items() if k >= segment_start})
            print(f"Tracking complete — {len(accumulated_masks)} total mask(s) accumulated.")
            break

        last_good_end = segment_start
        rerun = False
        done = False

        for first_lost in new_lost:
            accumulated_masks.update(
                {k: v for k, v in masks.items() if last_good_end <= k < first_lost}
            )

            lost_frame = read_frame_at(input_path, first_lost)
            action, text = get_recovery_action(lost_frame, first_lost, on_loss)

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
                prompts.append((first_lost, text))
                segment_start = first_lost
                print(f"Re-initializing from frame {first_lost} with prompt: '{text}'.")
                rerun = True
                break

        if done:
            break
        if not rerun:
            accumulated_masks.update({k: v for k, v in masks.items() if k >= last_good_end})
            print(f"All lost frames skipped — {len(accumulated_masks)} mask(s) total.")
            break

    n_frames = len(frame_paths) if frame_paths else (max(accumulated_masks.keys()) + 1 if accumulated_masks else 0)

    if empty_only:
        npy_path = Path(run["npy_dir"]) / "segmentation_masks.npy"
        if npy_path.exists():
            existing = np.load(npy_path, allow_pickle=True)
            accumulated_masks = {
                fi: mask for fi, mask in accumulated_masks.items()
                if fi >= len(existing)
                or is_empty_mask(frame_masks(existing[fi]).get(camera_name))
            }

    save_masks(accumulated_masks, frame_paths, output_path)
    if save_overlays_flag and frame_paths:
        save_overlays(accumulated_masks, frame_paths, output_path)
    if accumulated_masks:
        save_masks_npy(accumulated_masks, run["npy_dir"], camera_name, n_frames, empty_only=empty_only)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def clear_existing_masks(runs: list[dict], camera_names: list[str] | None = None) -> None:
    """Delete mask outputs for the given runs.

    camera_names=None  — delete the whole segmentation_masks.npy.
    camera_names=[...] — null out only those camera keys inside the .npy.
    """
    import shutil
    seen_npy_dirs: set[str] = set()
    for run in runs:
        npy_path = Path(run["npy_dir"]) / "segmentation_masks.npy"
        if run["npy_dir"] not in seen_npy_dirs:
            seen_npy_dirs.add(run["npy_dir"])
            if npy_path.exists():
                if camera_names is None:
                    npy_path.unlink()
                    print(f"Deleted: {npy_path}")
                else:
                    data = np.load(npy_path, allow_pickle=True)
                    frame_dicts = [frame_masks(d) for d in data]
                    for d in frame_dicts:
                        for cam in camera_names:
                            if cam in d:
                                d[cam] = None
                    np.save(npy_path, np.array(frame_dicts, dtype=object))
                    print(f"Cleared camera(s) {camera_names} in: {npy_path}")
        out_dir = Path(run["output"])
        if out_dir.exists():
            shutil.rmtree(out_dir)
            print(f"Deleted: {out_dir}")


def main():
    cfg_path = Path(__file__).parent.parent / "cfg" / "run_sam3_offline.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    loss_threshold: int  = OmegaConf.select(cfg, "loss_threshold", default=0)
    save_overlays_flag: bool = bool(OmegaConf.select(cfg, "save_overlays", default=True))
    on_loss: str         = OmegaConf.select(cfg, "on_loss", default="interactive")
    overwrite = OmegaConf.select(cfg, "overwrite", default=False)
    if not isinstance(overwrite, bool) and overwrite != "empty":
        overwrite = list(overwrite)

    runs = discover_recordings(cfg, overwrite=overwrite)
    if not runs:
        print("No valid runs discovered — check input_base, objects, and cameras in the config.")
        sys.exit(1)

    print(f"\nDiscovered {len(runs)} run(s):")
    for i, r in enumerate(runs):
        print(f"  [{i+1:3d}] {r['label']}")

    if overwrite is True or (isinstance(overwrite, list) and overwrite):
        print("\nClearing existing masks...")
        camera_names = overwrite if isinstance(overwrite, list) else None
        clear_existing_masks(runs, camera_names=camera_names)

    predictor = SAM3OfflinePredictor()

    for run_idx, run in enumerate(runs):
        print(f"\n{'='*60}")
        print(f"Run {run_idx + 1}/{len(runs)}: {run['label']}")
        print(f"  Input:  {run['input']}")
        print(f"  Output: {run['output']}")
        print(f"{'='*60}")
        try:
            run_single(predictor, run, loss_threshold, save_overlays_flag, on_loss, empty_only=(overwrite == "empty"))
        except Exception as exc:
            traceback.print_exc()
            print(f"ERROR: {exc} — skipping this run.")


if __name__ == "__main__":
    main()
