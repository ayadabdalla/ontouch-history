from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from touch.preprocessing.base import PreprocessingInterface


class TactileSensorInterface(ABC):
    """
    Contract for all tactile sensor implementations — real and simulated.

    Preprocessing is injected at construction time so different consumers
    can request different views of the same raw data without changing the
    sensor implementation.
    """

    def __init__(self, preprocessing: Optional[PreprocessingInterface] = None):
        self._preprocessing = preprocessing

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def _get_raw_frame(self) -> np.ndarray: ...

    @abstractmethod
    def get_serial(self) -> str: ...

    def get_frame(self) -> np.ndarray:
        raw = self._get_raw_frame()
        if self._preprocessing is not None:
            return self._preprocessing.apply(raw)
        return raw
