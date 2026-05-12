"""
Tests for the concrete Stage implementations in pipeline/stages.py.

Hardware-dependent stages (CaptureStage, SegmentStage, PoseStage,
RenderStage, PredictStage, ControlStage) are tested only for their
StageSkip behaviour when preconditions are not met — no real devices needed.
"""
import numpy as np
import pytest

from pipeline.base import Pipeline, PipelineContext, StageSkip
from pipeline.stages import LogStage, RecordStage, CaptureStage, SegmentStage, PoseStage


# ── LogStage ──────────────────────────────────────────────────────────────────

class TestLogStage:
    def test_does_not_raise_on_empty_context(self):
        LogStage().process(PipelineContext())

    def test_does_not_raise_on_populated_context(self, rgb_frame):
        ctx = PipelineContext(frame_idx=0)
        ctx.color = rgb_frame
        ctx.pose = np.eye(4, dtype=np.float32)
        LogStage(every_n=1).process(ctx)

    def test_only_logs_on_nth_frame(self, capsys):
        stage = LogStage(every_n=5)
        for i in range(10):
            stage.process(PipelineContext(frame_idx=i))
        out = capsys.readouterr().out
        # frames 0 and 5 should be logged, frames 1-4 and 6-9 should not
        assert "[frame 000000]" in out
        assert "[frame 000005]" in out
        assert "[frame 000001]" not in out


# ── RecordStage ───────────────────────────────────────────────────────────────

class TestRecordStage:
    def test_appends_one_record_per_process(self):
        stage = RecordStage()
        stage.process(PipelineContext())
        stage.process(PipelineContext())
        assert len(stage.records) == 2

    def test_records_frame_idx(self):
        stage = RecordStage()
        stage.process(PipelineContext(frame_idx=3))
        assert stage.records[0]["frame_idx"] == 3

    def test_records_are_independent_snapshots(self):
        import numpy as np
        stage = RecordStage()
        ctx = PipelineContext()
        ctx.pose = np.eye(4, dtype=np.float32)
        stage.process(ctx)
        ctx.pose = np.zeros((4, 4), dtype=np.float32)
        stage.process(ctx)
        # first record should still have identity pose
        np.testing.assert_array_equal(stage.records[0]["pose"], np.eye(4))

    def test_records_metrics_snapshot(self):
        stage = RecordStage()
        ctx = PipelineContext()
        ctx.metrics["loss"] = 0.42
        stage.process(ctx)
        ctx.metrics["loss"] = 0.99
        assert stage.records[0]["metrics"]["loss"] == pytest.approx(0.42)


# ── StageSkip precondition tests ──────────────────────────────────────────────

class TestCaptureStageSkip:
    def test_skips_when_camera_returns_none(self):
        class _NullCamera:
            def get_aligned_rgbd(self):
                return None, None, 1.0

        stage = CaptureStage(_NullCamera())
        with pytest.raises(StageSkip):
            stage.process(PipelineContext())


class TestSegmentStageSkip:
    def test_skips_when_no_color_in_context(self):
        from perception.base import StreamingSegmenterInterface

        class _DummySeg(StreamingSegmenterInterface):
            def initialize(self, frame, **kw): pass
            def update(self, frame): return np.ones(frame.shape[:2], dtype=np.uint8)

        stage = SegmentStage(_DummySeg())
        ctx = PipelineContext()  # no color set
        with pytest.raises(StageSkip):
            stage.process(ctx)


class TestPoseStageSkip:
    def test_skips_when_no_mask_in_context(self):
        from perception.base import PoseTrackerInterface

        class _DummyTracker(PoseTrackerInterface):
            def update(self, obs, **kw): return np.eye(4, dtype=np.float32)
            def reset(self): pass

        stage = PoseStage(_DummyTracker())
        ctx = PipelineContext()  # no mask set
        with pytest.raises(StageSkip):
            stage.process(ctx)
