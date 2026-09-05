"""Shared panel rendering for the DIGIT contact-contrast views.

Both the live sensor viewer (``touch/real/scripts/digit_contact_contrast_viewer.py``)
and the recorded-frames viewer (``visualization/scripts/visualize_digit_contact_contrast.py``)
draw the same row — current | filtered grey | filtered Turbo | background — so a gel
pressed live looks like the same gel pressed in a recording. Pure cv2/numpy: no torch,
no sensor imports, so a script in ``touch/`` can import it without dragging a layer in.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence

import cv2
import numpy as np

from touch.preprocessing.optical import ContactContrast


def gui_available() -> bool:
    """True when cv2 can actually open a window (false in a headless container)."""
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        return False
    try:
        cv2.namedWindow("__digit_probe__")
        cv2.destroyWindow("__digit_probe__")
        return True
    except cv2.error:
        return False


def label(img: np.ndarray, text: str, y: int = 25, scale: float = 0.55) -> np.ndarray:
    """White text with a black outline, so it stays readable over any tile."""
    out = img.copy()
    for color, thickness in ((0, 0, 0), 4), ((255, 255, 255), 2):
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, max(1, int(round(thickness * scale / 0.55))), cv2.LINE_AA)
    return out


def atomic_save(path: str, img: np.ndarray) -> None:
    """Write via a temp file + rename, so a reader never sees a half-written image."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, path)


def contrast_row(
    name: str,
    frame: np.ndarray,
    background: np.ndarray,
    filt: ContactContrast,
    note: Optional[str] = None,
) -> np.ndarray:
    """One sensor's four tiles side by side, in BGR (DIGIT frames arrive as RGB)."""
    gray = filt.apply(frame, background=background)
    current = label(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), f"{name} current")
    if note:
        # DIGIT tiles are ~240 px wide — one long note line runs off the edge, so
        # split on the double spaces the callers already use between fields.
        for i, line in enumerate(note.split("  ")):
            current = label(current, line.strip(), y=48 + 17 * i, scale=0.42)
    tiles = [
        current,
        label(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "contact contrast"),
        label(cv2.applyColorMap(gray, cv2.COLORMAP_TURBO), "contact contrast (turbo)"),
        label(cv2.cvtColor(background, cv2.COLOR_RGB2BGR), "background (ref)"),
    ]
    h = min(t.shape[0] for t in tiles)
    w = min(t.shape[1] for t in tiles)
    return cv2.hconcat([cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA) for t in tiles])


def stack_rows(rows: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """Vertically stack rows of possibly differing widths, scaling to the narrowest."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    w = min(r.shape[1] for r in rows)
    scaled: List[np.ndarray] = [
        r if r.shape[1] == w
        else cv2.resize(r, (w, max(1, int(round(r.shape[0] * w / r.shape[1])))),
                        interpolation=cv2.INTER_AREA)
        for r in rows
    ]
    return cv2.vconcat(scaled)
