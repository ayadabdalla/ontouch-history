import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class ForceCalibration(PreprocessingInterface):
    """
    Map raw magnetic sensor readings to calibrated force/torque values.

    Expects a calibration matrix K (n_outputs × n_inputs) set via set_calibration().
    """

    def __init__(self):
        self._K: np.ndarray | None = None

    def set_calibration(self, K: np.ndarray) -> None:
        self._K = K

    def apply(self, raw: np.ndarray) -> np.ndarray:
        if self._K is None:
            return raw
        return (self._K @ raw.flatten()).astype(np.float32)
