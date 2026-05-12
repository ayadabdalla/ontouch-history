"""
Verify the perception ABCs enforce their contracts and that minimal
concrete implementations satisfy them without hardware or ML dependencies.
"""
import numpy as np
import pytest

from perception.base import (
    StreamingSegmenterInterface,
    PoseTrackerInterface,
    FeatureMatcherInterface,
)


# ── minimal concrete implementations ─────────────────────────────────────────

class _DummySegmenter(StreamingSegmenterInterface):
    def initialize(self, frame: np.ndarray, **kwargs) -> None:
        self._shape = frame.shape[:2]

    def update(self, frame: np.ndarray):
        return np.ones(self._shape, dtype=np.uint8)


class _DummyPoseTracker(PoseTrackerInterface):
    def update(self, observation, **kwargs) -> np.ndarray:
        return np.eye(4, dtype=np.float32)

    def reset(self) -> None:
        pass


class _DummyMatcher(FeatureMatcherInterface):
    def match(self, img0: np.ndarray, img1: np.ndarray, **kwargs) -> np.ndarray:
        return np.zeros((1, 4), dtype=np.float32)


# ── StreamingSegmenterInterface ───────────────────────────────────────────────

class TestStreamingSegmenterInterface:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            StreamingSegmenterInterface()

    def test_concrete_subclass_instantiates(self):
        seg = _DummySegmenter()
        assert isinstance(seg, StreamingSegmenterInterface)

    def test_initialize_and_update(self, rgb_frame):
        seg = _DummySegmenter()
        seg.initialize(rgb_frame)
        mask = seg.update(rgb_frame)
        assert mask.shape == rgb_frame.shape[:2]
        assert mask.dtype == np.uint8

    def test_default_reset_does_not_raise(self, rgb_frame):
        seg = _DummySegmenter()
        seg.initialize(rgb_frame)
        seg.reset()  # default implementation — must not raise


# ── PoseTrackerInterface ──────────────────────────────────────────────────────

class TestPoseTrackerInterface:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            PoseTrackerInterface()

    def test_update_returns_4x4(self):
        tracker = _DummyPoseTracker()
        pose = tracker.update(object())
        assert pose.shape == (4, 4)

    def test_reset_callable(self):
        tracker = _DummyPoseTracker()
        tracker.reset()


# ── FeatureMatcherInterface ───────────────────────────────────────────────────

class TestFeatureMatcherInterface:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            FeatureMatcherInterface()

    def test_match_returns_nx4(self, rgb_frame):
        matcher = _DummyMatcher()
        result = matcher.match(rgb_frame, rgb_frame)
        assert result.ndim == 2
        assert result.shape[1] == 4

    def test_match_dtype_is_float32(self, rgb_frame):
        result = _DummyMatcher().match(rgb_frame, rgb_frame)
        assert result.dtype == np.float32
