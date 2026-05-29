import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class DeformationMap(PreprocessingInterface):
    """
    Compute a contact deformation map from a background-subtracted frame.

    Returns a single-channel float32 array representing per-pixel deformation
    magnitude (L2 norm across colour channels after background subtraction).
    """

    def apply(self, raw: np.ndarray) -> np.ndarray:
        diff = raw.astype(np.float32) - 128.0
        if diff.ndim == 3:
            return np.linalg.norm(diff, axis=2).astype(np.float32)
        return np.abs(diff).astype(np.float32)
