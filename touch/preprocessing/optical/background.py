from abc import abstractmethod
from typing import Optional
import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class BackgroundSubtraction(PreprocessingInterface):
    """Subtract a reference (no-contact) background frame from raw tactile frames."""

    def __init__(self):
        self._background: Optional[np.ndarray] = None

    def set_background(self, frame: np.ndarray) -> None:
        self._background = frame.astype(np.float32)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        if self._background is None:
            return raw
        diff = raw.astype(np.float32) - self._background
        return np.clip(diff + 128, 0, 255).astype(np.uint8)
