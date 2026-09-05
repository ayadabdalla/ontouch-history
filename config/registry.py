"""
ComponentRegistry — maps YAML string keys to concrete classes.

Usage examples:: (A concept, currently not wired up to a config loader)

    registry.register("sam2", SAM2Segmentator)
    registry.register("icp",  SingleObjectPoseTracker)

    # In a factory / config loader:
    cls = registry.get("sam2")
    instance = cls(**cfg)

    # Or use the class decorator:
    @registry.add("orbbec")
    class OrbbecCamera(CameraInterface): ...
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type


class ComponentRegistry:
    """
    Flat key→class registry.  Keys are the strings used in YAML configs.
    Namespacing is the caller's responsibility (e.g. "camera.orbbec").
    """

    def __init__(self) -> None:
        self._registry: Dict[str, Type] = {}

    def register(self, key: str, cls: Type) -> None:
        if key in self._registry:
            raise KeyError(f"Key '{key}' is already registered as {self._registry[key].__name__}.")
        self._registry[key] = cls

    def add(self, key: str) -> Callable[[Type], Type]:
        """Class decorator: @registry.add('key')"""
        def decorator(cls: Type) -> Type:
            self.register(key, cls)
            return cls
        return decorator

    def get(self, key: str) -> Type:
        if key not in self._registry:
            raise KeyError(
                f"Unknown component '{key}'. "
                f"Registered keys: {sorted(self._registry)}"
            )
        return self._registry[key]

    def build(self, key: str, **kwargs: Any) -> Any:
        """Instantiate a registered class with keyword arguments."""
        return self.get(key)(**kwargs)

    def keys(self):
        return self._registry.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def __repr__(self) -> str:
        return f"ComponentRegistry({sorted(self._registry.keys())})"


# ── Global registry ───────────────────────────────────────────────────────────

registry = ComponentRegistry()

# ── Pre-populate with known components ───────────────────────────────────────
# Lazy imports avoid pulling in heavy dependencies at import time.

def _try_register(key: str, import_fn: "Callable[[], Type]") -> None:
    """Register one component, silently skip if its dependency is missing."""
    try:
        registry.register(key, import_fn())
    except Exception:
        pass


def _populate() -> None:
    # cameras
    _try_register("camera.orbbec",    lambda: __import__("hardware.cameras.orbbec", fromlist=["OrbbecCamera"]).OrbbecCamera)
    _try_register("camera.realsense", lambda: __import__("hardware.cameras.realsense", fromlist=["RealSenseCamera"]).RealSenseCamera)
    # tactile sensors
    _try_register("sensor.digit",        lambda: __import__("touch.real.digit", fromlist=["DigitSensor"]).DigitSensor)
    _try_register("sensor.digit.remote", lambda: __import__("touch.real.digit_zmq_client", fromlist=["RemoteDigitSensor"]).RemoteDigitSensor)
    # segmentation
    _try_register("seg.sam2",  lambda: __import__("perception.segmentation.sam2", fromlist=["SAM2Segmentator"]).SAM2Segmentator)
    _try_register("seg.sam3",  lambda: __import__("perception.segmentation.sam3", fromlist=["SAM3Segmentator"]).SAM3Segmentator)
    _try_register("recon.icp",   lambda: __import__("perception.threed.rgbd_object_pose_estimator", fromlist=["RGBDObjectPoseEstimator"]).RGBDObjectPoseEstimator)
    _try_register("recon.sam3d", lambda: __import__("perception.threed.sam3d_pose_estimator", fromlist=["SAM3DPoseEstimator"]).SAM3DPoseEstimator)
    _try_register("recon.foundationpose", lambda: __import__("perception.threed.foundationpose_pose_estimator", fromlist=["FoundationPoseEstimator"]).FoundationPoseEstimator)
    # pose tracking
    _try_register("track.icp", lambda: __import__("perception.threed.icp_tracker", fromlist=["SingleObjectPoseTracker"]).SingleObjectPoseTracker)
    # feature matching
    _try_register("match.roma",      lambda: __import__("perception.feature_matching.roma", fromlist=["RoMaMatcher"]).RoMaMatcher)
    _try_register("match.cotracker", lambda: __import__("perception.feature_matching.cotracker", fromlist=["CoTrackerMatcher"]).CoTrackerMatcher)
    # preprocessing (pure numpy — always available)
    _try_register("prep.bg_sub",     lambda: __import__("touch.preprocessing.optical.background", fromlist=["BackgroundSubtraction"]).BackgroundSubtraction)
    _try_register("prep.contact",    lambda: __import__("touch.preprocessing.optical.contact_contrast", fromlist=["ContactContrast"]).ContactContrast)
    _try_register("prep.normalize",  lambda: __import__("touch.preprocessing.optical.normalization", fromlist=["ChannelNormalization"]).ChannelNormalization)
    _try_register("prep.deformation",lambda: __import__("touch.preprocessing.optical.deformation", fromlist=["DeformationMap"]).DeformationMap)
    _try_register("prep.force_cal",  lambda: __import__("touch.preprocessing.magnetic.force_calibration", fromlist=["ForceCalibration"]).ForceCalibration)
    _try_register("prep.field_norm", lambda: __import__("touch.preprocessing.magnetic.field_normalization", fromlist=["FieldNormalization"]).FieldNormalization)


_populate()
