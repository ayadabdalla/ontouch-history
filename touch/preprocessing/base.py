from abc import ABC, abstractmethod
import numpy as np


class PreprocessingInterface(ABC):
    """Contract for all tactile sensor preprocessing strategies."""

    @abstractmethod
    def apply(self, raw: np.ndarray) -> np.ndarray:
        """Transform raw sensor data into processed output."""
        ...
