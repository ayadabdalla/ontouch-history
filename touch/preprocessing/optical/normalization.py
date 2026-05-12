import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class ChannelNormalization(PreprocessingInterface):
    """Per-channel min-max normalization to [0, 255]."""

    def apply(self, raw: np.ndarray) -> np.ndarray:
        out = np.empty_like(raw, dtype=np.uint8)
        for c in range(raw.shape[2] if raw.ndim == 3 else 1):
            ch = raw[..., c] if raw.ndim == 3 else raw
            lo, hi = ch.min(), ch.max()
            if hi > lo:
                out[..., c] = ((ch - lo) / (hi - lo) * 255).astype(np.uint8)
            else:
                out[..., c] = 0
        return out
