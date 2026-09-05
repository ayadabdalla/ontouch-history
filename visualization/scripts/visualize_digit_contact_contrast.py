#!/usr/bin/env python3
"""
Run the DIGIT contact-contrast filter over recorded frames on disk.

Same filter and same panel as the live view
(``touch/real/scripts/digit_contact_contrast_viewer.py``): signed background
difference, luma, CLAHE, min-max stretch, gamma — see
``touch.preprocessing.optical.ContactContrast``.

``--path`` accepts any of:
  * an extracted recording dir      (…/extracted_recording_123/, holds digit_left_frames/)
  * a root to walk for recordings   (…/strawberry/ — every recording under it, in order)
  * a plain folder of DIGIT images  (any directory of frames; --side is then ignored)

Pointing at a root walks the whole tree through the dataset's own discovery, which
on a full instance directory means tens of seconds before the first frame appears —
name the recording directly when you already know which one you want.

Usage:
    # step through a recording in a window
    python visualize_digit_contact_contrast.py --path /d2t_data/fruits/strawberry/strawberry_0

    # headless: write every panel as a PNG, or an mp4
    python visualize_digit_contact_contrast.py --path <recording> --out /tmp/contrast
    python visualize_digit_contact_contrast.py --path <recording> --video /tmp/contrast.mp4

    # only the frames the contact detector calls contact, scored in the corner
    python visualize_digit_contact_contrast.py --path <recording> --contact --contact-only

Keys (window mode): space / n / → next, p / ← previous, a autoplay, q / ESC quit.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from touch.preprocessing.optical import ContactContrast
from visualization.contact_contrast_panel import (
    atomic_save,
    contrast_row,
    gui_available,
    label,
    stack_rows,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class Stream:
    """One side's frames, plus the per-frame contact score when it was asked for."""
    name: str
    paths: List[str]
    scores: Optional[np.ndarray] = None


def _list_images(folder: str) -> List[str]:
    return sorted(
        p for p in glob(os.path.join(folder, "*"))
        if os.path.splitext(p)[1].lower() in _IMAGE_EXTS
    )


def _resolve_recordings(path: str) -> List[str]:
    """Recording dirs under ``path``, or ``[path]`` when it is one (or a plain folder)."""
    p = Path(path)
    if not p.is_dir():
        raise SystemExit(f"--path is not a directory: {path}")
    if any((p / f"digit_{side}_frames").is_dir() for side in ("left", "right")):
        return [str(p)]

    from touch.dataset.discovery import discover_interactive_controller
    found = [rec.root for rec in discover_interactive_controller(str(p))]
    if found:
        return found
    if _list_images(str(p)):
        return [str(p)]                      # plain folder of frames
    raise SystemExit(
        f"No DIGIT frames under {path} — expected digit_left_frames/ or digit_right_frames/, "
        "an extracted_*/ recording, or a directory of images."
    )


def _open_streams(recording: str, side: str, want_scores: bool,
                  bg_frame: int, window: int, cache_dir: Optional[str]) -> List[Stream]:
    """Frame lists for the requested side(s) of one recording."""
    sides = ["left", "right"] if side == "both" else [side]
    streams: List[Stream] = []
    for s in sides:
        folder = os.path.join(recording, f"digit_{s}_frames")
        if not os.path.isdir(folder):
            continue
        paths = _list_images(folder)
        if paths:
            streams.append(Stream(name=s, paths=paths))

    if not streams:                          # plain folder of images
        paths = _list_images(recording)
        if paths:
            streams.append(Stream(name=Path(recording).name, paths=paths))

    if want_scores:
        for st in streams:
            st.scores = _scores_for(recording, st, bg_frame, window, cache_dir)
    return streams


def _scores_for(recording: str, stream: Stream, bg_frame: int,
                window: int, cache_dir: Optional[str]) -> np.ndarray:
    """Contact score per frame — the cached path when this is a real recording side.

    Imported lazily: it pulls in torch/torchvision through the Sparsh input
    builder, and every other mode of this script is numpy + cv2 only.
    """
    from touch.dataset.d2t_dataset import digit_contact_scores, digit_contact_scores_cached

    if stream.name in ("left", "right") and os.path.isdir(
        os.path.join(recording, f"digit_{stream.name}_frames")
    ):
        return digit_contact_scores_cached(
            recording, stream.name, bg_frame=bg_frame, window=window, cache_dir=cache_dir
        )
    return digit_contact_scores(stream.paths, bg_frame=bg_frame, window=window)


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _background(stream: Stream, bg_frame: int) -> np.ndarray:
    """The bg_frame-th frame (1-based), clamped — same convention as D2TDataset."""
    idx = min(max(int(bg_frame) - 1, 0), len(stream.paths) - 1)
    return _load_rgb(stream.paths[idx])


def _panel(streams: List[Stream], backgrounds: List[np.ndarray], idx: int,
           filt: ContactContrast, threshold: float, title: str) -> Optional[np.ndarray]:
    rows = []
    for stream, bg in zip(streams, backgrounds):
        if idx >= len(stream.paths):
            continue
        note = f"frame {idx}/{len(stream.paths) - 1}"
        if stream.scores is not None and idx < len(stream.scores):
            score = float(stream.scores[idx])
            note += f"  score={score:.4f}" + ("  CONTACT" if score > threshold else "")
        rows.append(contrast_row(stream.name, _load_rgb(stream.paths[idx]), bg, filt, note))
    panel = stack_rows(rows)
    return label(panel, title, y=panel.shape[0] - 10) if panel is not None else None


def _frame_indices(streams: List[Stream], args) -> List[int]:
    """Indices to visit — the frame range, minus non-contact frames if asked."""
    n = min(len(s.paths) for s in streams)
    stop = n if args.stop is None else min(args.stop, n)
    indices = list(range(max(args.start, 0), stop, max(args.step, 1)))
    if not args.contact_only:
        return indices
    if any(s.scores is None for s in streams):
        raise SystemExit("--contact-only needs --contact (the scores it filters on)")
    # Every side must register contact: one gel touching means the object is not
    # yet between them (see the require: both note in CLAUDE.md).
    return [
        i for i in indices
        if all(i < len(s.scores) and float(s.scores[i]) > args.contact_threshold
               for s in streams)
    ]


def _run_window(streams, backgrounds, indices, filt, args, title) -> bool:
    """Step/autoplay through the panels. Returns False when the user quit."""
    win = "DIGIT contact contrast"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    autoplay = args.autoplay
    k = 0
    while 0 <= k < len(indices):
        panel = _panel(streams, backgrounds, indices[k], filt, args.contact_threshold,
                       f"{title}  [{k + 1}/{len(indices)}]")
        if panel is None:
            k += 1
            continue
        cv2.imshow(win, panel)
        if args.save:
            atomic_save(args.save, panel)
        key = cv2.waitKey(max(1, int(1000 / args.fps)) if autoplay else 0) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyAllWindows()
            return False
        if key == ord("a"):
            autoplay = not autoplay
            continue
        if key in (ord("p"), 81):            # 81 = left arrow
            k = max(k - 1, 0)
            continue
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return False
        k += 1
    cv2.destroyAllWindows()
    return True


def _run_export(streams, backgrounds, indices, filt, args, title, out_dir, video_path) -> None:
    """Write every panel to PNGs and/or an mp4, printing progress."""
    writer = None
    writer_size = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    try:
        for k, idx in enumerate(indices):
            panel = _panel(streams, backgrounds, idx, filt, args.contact_threshold,
                           f"{title}  [{k + 1}/{len(indices)}]")
            if panel is None:
                continue
            if out_dir:
                cv2.imwrite(os.path.join(out_dir, f"{idx:06d}.png"), panel)
            if video_path:
                if writer is None:
                    os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
                    writer_size = (panel.shape[1], panel.shape[0])
                    writer = cv2.VideoWriter(
                        video_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, writer_size
                    )
                    if not writer.isOpened():
                        raise SystemExit(f"Could not open video writer for {video_path}")
                # The size is fixed by the first panel — a later one that differs
                # (a side dropping out mid-recording) is written silently black
                # unless it is resized to match.
                if (panel.shape[1], panel.shape[0]) != writer_size:
                    panel = cv2.resize(panel, writer_size, interpolation=cv2.INTER_AREA)
                writer.write(panel)
            if args.save:
                atomic_save(args.save, panel)
            if (k + 1) % 50 == 0 or k + 1 == len(indices):
                print(f"  {k + 1}/{len(indices)} frames", flush=True)
    finally:
        if writer is not None:
            writer.release()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", required=True,
                   help="Recording dir, a root to walk, or a folder of DIGIT images")
    p.add_argument("--side", choices=["left", "right", "both"], default="both",
                   help="Which gel to show (default: both)")
    p.add_argument("--bg-frame", type=int, default=3,
                   help="1-based frame used as the no-contact reference (default: 3)")
    p.add_argument("--start", type=int, default=0, help="First frame index (default: 0)")
    p.add_argument("--stop", type=int, default=None, help="Stop before this frame index")
    p.add_argument("--step", type=int, default=1, help="Frame stride (default: 1)")
    p.add_argument("--contact", action="store_true",
                   help="Score every frame with the DIGIT contact detector and show it")
    p.add_argument("--contact-only", action="store_true",
                   help="Keep only frames scoring above --contact-threshold (implies --contact)")
    p.add_argument("--contact-threshold", type=float, default=None,
                   help="Contact threshold (default: D2TDataset's 0.017)")
    p.add_argument("--contact-window", type=int, default=None,
                   help="Rolling window of the contact detector (default: D2TDataset's 5)")
    p.add_argument("--score-cache", metavar="DIR", default=None,
                   help="Memoise contact scores here (shared with the trackers/calibration)")
    p.add_argument("--clahe-clip", type=float, default=24.0,
                   help="CLAHE clip limit; 0 disables CLAHE (default: 24.0)")
    p.add_argument("--clahe-tile", type=int, default=4,
                   help="CLAHE tile grid, N x N (default: 4)")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="Gamma of the final LUT; <1 brightens midtones (default: 0.5)")
    p.add_argument("--no-normalize", action="store_true",
                   help="Skip the min-max stretch before the gamma LUT")
    p.add_argument("--out", metavar="DIR", default=None,
                   help="Write each panel as DIR/<frame>.png (per recording subdir)")
    p.add_argument("--video", metavar="PATH", default=None,
                   help="Write the panels to an mp4 (per recording when several)")
    p.add_argument("--save", metavar="PATH", default=None,
                   help="Keep overwriting PATH with the current panel (headless preview)")
    p.add_argument("--fps", type=float, default=10.0,
                   help="Playback/export frame rate (default: 10)")
    p.add_argument("--autoplay", action="store_true",
                   help="Start the window advancing on its own instead of on keypress")
    args = p.parse_args()

    from touch.dataset.d2t_dataset import CONTACT_THRESHOLD, CONTACT_WINDOW
    if args.contact_threshold is None:
        args.contact_threshold = CONTACT_THRESHOLD
    if args.contact_window is None:
        args.contact_window = CONTACT_WINDOW
    if args.contact_only:
        args.contact = True

    filt = ContactContrast(
        clahe_clip=args.clahe_clip,
        clahe_tile=(args.clahe_tile, args.clahe_tile),
        gamma=args.gamma,
        normalize=not args.no_normalize,
    )

    recordings = _resolve_recordings(args.path)
    print(f"[contrast] {len(recordings)} recording(s) under {args.path}")

    export = bool(args.out or args.video)
    gui = gui_available() if not export else False
    if not export and not gui and not args.save:
        raise SystemExit("No display available — rerun with --out, --video or --save.")

    multi = len(recordings) > 1
    for rec in recordings:
        streams = _open_streams(rec, args.side, args.contact,
                                args.bg_frame, args.contact_window, args.score_cache)
        if not streams:
            print(f"[contrast] {rec}: no frames for side={args.side}, skipping")
            continue
        backgrounds = [_background(s, args.bg_frame) for s in streams]
        indices = _frame_indices(streams, args)
        title = Path(rec).name
        print(f"[contrast] {title}: {len(indices)} frame(s), "
              f"sides={[s.name for s in streams]}")
        if not indices:
            continue

        if export:
            out_dir = os.path.join(args.out, title) if (args.out and multi) else args.out
            video = args.video
            if video and multi:
                stem, ext = os.path.splitext(args.video)
                video = f"{stem}_{title}{ext}"
            _run_export(streams, backgrounds, indices, filt, args, title, out_dir, video)
            if out_dir:
                print(f"[contrast] wrote panels to {out_dir}/")
            if video:
                print(f"[contrast] wrote {video}")
        elif gui:
            if not _run_window(streams, backgrounds, indices, filt, args, title):
                break
        else:                                 # headless --save: stream to the file
            _run_export(streams, backgrounds, indices, filt, args, title, None, None)


if __name__ == "__main__":
    sys.exit(main())
