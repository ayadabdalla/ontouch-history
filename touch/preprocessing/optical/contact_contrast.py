from typing import Optional, Tuple

import cv2
import numpy as np

from touch.preprocessing.base import PreprocessingInterface

# BT.601 luma — the same weights the D2T dataset viewer used inline.
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _to_float01(img: np.ndarray) -> np.ndarray:
    """Integer frames are assumed 0-255; float frames are assumed already in [0, 1]."""
    arr = np.asarray(img)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / 255.0
    return arr.astype(np.float32, copy=False)


class ContactContrast(PreprocessingInterface):
    """Signed background difference of an optical tactile frame, contrast-stretched.

    Extracted from ``visualization/scripts/visualize_depth_to_touch_dataset.py``,
    where it was the inline "Digit diff" tile. Kept as a preprocessing strategy so
    the same view is available live (inject it into a ``TactileSensorInterface``)
    and offline (the dataset viewer calls it per sample).

    The gel's no-contact image is not flat — it carries the LED gradient and the
    gel's own standing deformation — so contact is only a few counts on top of a
    strongly structured background. Hence: subtract the reference, keep the
    **sign** (indentation and release push opposite ways; ``cv2.absdiff`` throws
    that away), collapse to luma, then CLAHE + min-max + gamma to pull those few
    counts up to something an eye can read. 0 change maps to mid-grey (127), so a
    resting gel shows as flat grey rather than black.

    The stretch is per-frame and unbounded — output brightness is *not*
    comparable across frames, and a no-contact frame gets stretched into noise
    just as hard as a pressed one. This is a display/inspection filter, not a
    contact metric; for that see ``touch.dataset.d2t_dataset.digit_contact_scores``.

    Args:
        background: reference (no-contact) frame; may also be set later via
            :meth:`set_background` or passed per call to :meth:`apply`.
        clahe_clip: CLAHE clip limit; <= 0 disables the CLAHE step.
        clahe_tile: CLAHE tile grid.
        gamma: exponent of the final LUT; < 1 brightens midtones, 1.0 disables it.
        normalize: min-max stretch to the full 0-255 range before the gamma LUT.
    """

    def __init__(
        self,
        background: Optional[np.ndarray] = None,
        clahe_clip: float = 24.0,
        clahe_tile: Tuple[int, int] = (4, 4),
        gamma: float = 0.5,
        normalize: bool = True,
    ) -> None:
        self._background: Optional[np.ndarray] = None
        if background is not None:
            self.set_background(background)
        self.gamma = float(gamma)
        self.normalize = bool(normalize)
        self._clahe = (
            cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=tuple(clahe_tile))
            if clahe_clip > 0
            else None
        )
        self._lut = (
            (np.power(np.arange(256) / 255.0, self.gamma) * 255).astype(np.uint8)
            if self.gamma != 1.0
            else None
        )

    # ── background ────────────────────────────────────────────────────────────

    def set_background(self, frame: np.ndarray) -> None:
        """Pin the reference frame. Stored as float [0, 1] HWC."""
        self._background = _to_float01(frame)

    @property
    def background(self) -> Optional[np.ndarray]:
        return self._background

    # ── stages ────────────────────────────────────────────────────────────────

    def signed_diff(self, raw: np.ndarray, background: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-channel signed difference against the reference, float in [-1, 1].

        With no reference available the frame is returned unchanged (in [0, 1]),
        which lands in the upper half of the display range — the same fallback
        the dataset viewer had, and a visible cue that no background was set.
        """
        img = _to_float01(raw)
        bg = self._background if background is None else _to_float01(background)
        if bg is None:
            return img
        if bg.shape[:2] != img.shape[:2]:
            bg = cv2.resize(bg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        return img - bg

    def signed_luma(self, raw: np.ndarray, background: Optional[np.ndarray] = None) -> np.ndarray:
        """Signed difference collapsed to a single luma channel, float in [-1, 1]."""
        signed = self.signed_diff(raw, background)
        if signed.ndim == 2:
            return signed
        if signed.shape[2] != 3:
            raise ValueError(f"Expected a 3-channel RGB frame, got shape {signed.shape}")
        return signed @ _LUMA

    # ── PreprocessingInterface ────────────────────────────────────────────────

    def apply(self, raw: np.ndarray, background: Optional[np.ndarray] = None) -> np.ndarray:
        """Full filter: signed diff -> luma -> mid-grey encode -> CLAHE -> stretch -> gamma.

        Returns a single-channel uint8 image, 127 = no change.
        """
        gray = self.signed_luma(raw, background)
        out = np.clip(gray * 0.5 + 0.5, 0.0, 1.0)
        out = (out * 255.0).round().astype(np.uint8)
        if self._clahe is not None:
            out = self._clahe.apply(out)
        if self.normalize:
            out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        if self._lut is not None:
            out = self._lut[out]
        return out

    def apply_colormap(
        self,
        raw: np.ndarray,
        background: Optional[np.ndarray] = None,
        colormap: int = cv2.COLORMAP_TURBO,
    ) -> np.ndarray:
        """:meth:`apply` rendered through an OpenCV colormap — returns BGR uint8."""
        return cv2.applyColorMap(self.apply(raw, background), colormap)
