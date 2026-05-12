import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class FieldNormalization(PreprocessingInterface):
    """Subtract baseline magnetic field and normalize to unit range."""

    def __init__(self):
        self._baseline: np.ndarray | None = None

    def set_baseline(self, baseline: np.ndarray) -> None:
        self._baseline = baseline.astype(np.float32)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        data = raw.astype(np.float32)
        if self._baseline is not None:
            data = data - self._baseline
        norm = np.linalg.norm(data)
        return data / norm if norm > 0 else data
