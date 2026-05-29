from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class CameraIntrinsics:
    """Unified intrinsics for all camera types."""
    def __init__(self, fx: float, fy: float, cx: float, cy: float,
                 k1: float = 0.0, k2: float = 0.0, p1: float = 0.0,
                 p2: float = 0.0, k3: float = 0.0):
        self.fx = fx
        self.fy = fy
        self.ppx = cx
        self.ppy = cy
        self.k1 = k1
        self.k2 = k2
        self.p1 = p1
        self.p2 = p2
        self.k3 = k3

    def __getitem__(self, key):
        return getattr(self, key)


class CameraInterface(ABC):
    """Contract for all camera implementations — real and simulated."""

    def __init__(self):
        self.pipeline = None

    @abstractmethod
    def initialize_stream(self, **kwargs) -> None: ...

    @abstractmethod
    def get_image_from_stream(self, frame_index: int = 0) -> Optional[np.ndarray]: ...

    @abstractmethod
    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]: ...

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics: ...

    def stop_stream(self) -> None:
        if self.pipeline:
            self.pipeline.stop()
