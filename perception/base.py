from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class ObjectPoseResult:
    """Standardized output of ObjectPoseInterface.update()."""
    pose_matrix: np.ndarray       # 4×4 homogeneous, camera frame
    mesh: Optional[Any] = None    # present for reconstruction-capable backends (e.g. SAM3D)
    extras: Dict[str, Any] = field(default_factory=dict)


class StreamingSegmenterInterface(ABC):
    """
    Contract for online/streaming 2-D segmentation models (SAM2, SAM3, …).

    Lifecycle: initialize() once on the first frame with a prompt, then
    call update() for every subsequent frame.
    """

    @abstractmethod
    def initialize(self, frame: np.ndarray, **kwargs: Any) -> None:
        """Set the first frame and prompt (points, labels, text, …)."""
        ...

    @abstractmethod
    def update(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Process the next frame; return a binary mask [H, W] or None."""
        ...

    def reset(self) -> None:
        """Reset internal streaming state (default: no-op)."""


class PoseTrackerInterface(ABC):
    """Contract for point-cloud-level incremental pose trackers (ICP, FPFH+ICP, …)."""

    @abstractmethod
    def update(self, observation: Any, **kwargs: Any) -> np.ndarray:
        """Align observation to the target; return 4×4 pose matrix."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset tracker to identity pose."""
        ...


class ObjectPoseInterface(ABC):
    """
    Contract for RGBD-level object pose inference (ICP wrapper, SAM3D, …).

    Both stateless per-frame backends (SAM3D) and stateful trackers
    (ICP-based) implement this interface.  Check `stateful` to know whether
    frame order matters.
    """

    stateful: bool = False  # True if the backend accumulates state across frames

    @abstractmethod
    def update(
        self,
        *,
        color: np.ndarray,
        mask: np.ndarray,
        depth: np.ndarray,
        **kwargs: Any,
    ) -> ObjectPoseResult:
        """Infer object 3-D state from one RGBD frame; return pose ± mesh."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset any accumulated state."""
        ...


class FeatureMatcherInterface(ABC):
    """Contract for pairwise feature matchers (RoMa, CoTracker, …)."""

    @abstractmethod
    def match(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Match img0 ↔ img1.

        Returns correspondences as float32 array [N, 4]: (x0, y0, x1, y1)
        in pixel coordinates.
        """
        ...
