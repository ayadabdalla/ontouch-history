import numpy as np
import pytest

from pipeline.base import PipelineContext


class TestPipelineContextDefaults:
    def test_frame_idx_starts_at_zero(self):
        assert PipelineContext().frame_idx == 0

    def test_timestamp_is_set_on_construction(self):
        import time
        before = time.time()
        ctx = PipelineContext()
        assert ctx.timestamp >= before

    def test_optional_fields_are_none(self):
        ctx = PipelineContext()
        assert ctx.color is None
        assert ctx.depth is None
        assert ctx.mask is None
        assert ctx.pose is None
        assert ctx.force is None

    def test_dict_fields_are_empty(self):
        ctx = PipelineContext()
        assert ctx.depth_patches == {}
        assert ctx.tactile_frames == {}
        assert ctx.metrics == {}
        assert ctx.extras == {}

    def test_depth_scale_default(self):
        assert PipelineContext().depth_scale == 1.0


class TestPipelineContextReset:
    def test_reset_increments_frame_idx(self):
        ctx = PipelineContext()
        ctx.reset()
        assert ctx.frame_idx == 1

    def test_reset_clears_color(self, rgb_frame):
        ctx = PipelineContext()
        ctx.color = rgb_frame
        ctx.reset()
        assert ctx.color is None

    def test_reset_clears_depth(self, depth_frame):
        ctx = PipelineContext()
        ctx.depth = depth_frame
        ctx.reset()
        assert ctx.depth is None

    def test_reset_clears_mask(self, binary_mask):
        ctx = PipelineContext()
        ctx.mask = binary_mask
        ctx.reset()
        assert ctx.mask is None

    def test_reset_clears_pose(self):
        ctx = PipelineContext()
        ctx.pose = np.eye(4)
        ctx.reset()
        assert ctx.pose is None

    def test_reset_clears_extras(self):
        ctx = PipelineContext()
        ctx.extras["foo"] = "bar"
        ctx.reset()
        assert ctx.extras == {}

    def test_reset_clears_metrics(self):
        ctx = PipelineContext()
        ctx.metrics["loss"] = 0.5
        ctx.reset()
        assert ctx.metrics == {}

    def test_reset_returns_self(self):
        ctx = PipelineContext()
        returned = ctx.reset()
        assert returned is ctx

    def test_multiple_resets_count_correctly(self):
        ctx = PipelineContext()
        for i in range(5):
            ctx.reset()
        assert ctx.frame_idx == 5
