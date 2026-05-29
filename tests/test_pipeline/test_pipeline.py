import numpy as np
import pytest

from pipeline.base import Pipeline, PipelineContext, Stage, StageSkip


# ── test helpers ──────────────────────────────────────────────────────────────

class _RecordingStage(Stage):
    """Appends its name to ctx.extras['order'] each time it processes."""
    def __init__(self, name: str):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def process(self, ctx: PipelineContext) -> None:
        ctx.extras.setdefault("order", []).append(self._name)


class _SkippingStage(Stage):
    """Always raises StageSkip."""
    def process(self, ctx: PipelineContext) -> None:
        raise StageSkip


class _WritingStage(Stage):
    """Writes a value into ctx.metrics."""
    def __init__(self, key: str, value):
        self._key = key
        self._value = value

    def process(self, ctx: PipelineContext) -> None:
        ctx.metrics[self._key] = self._value


class _LifecycleStage(Stage):
    """Tracks initialize and teardown calls."""
    def __init__(self):
        self.initialized = False
        self.torn_down = False

    def initialize(self):
        self.initialized = True

    def teardown(self):
        self.torn_down = True

    def process(self, ctx: PipelineContext) -> None:
        pass


# ── Pipeline construction ─────────────────────────────────────────────────────

class TestPipelineConstruction:
    def test_add_returns_self_for_chaining(self):
        pipeline = Pipeline()
        returned = pipeline.add(_RecordingStage("a"))
        assert returned is pipeline

    def test_chain_adds_multiple_stages(self):
        pipeline = (
            Pipeline()
            .add(_RecordingStage("a"))
            .add(_RecordingStage("b"))
            .add(_RecordingStage("c"))
        )
        assert len(pipeline._stages) == 3

    def test_empty_pipeline_has_no_stages(self):
        assert len(Pipeline()._stages) == 0


# ── Pipeline.step ─────────────────────────────────────────────────────────────

class TestPipelineStep:
    def test_stages_execute_in_order(self):
        pipeline = (
            Pipeline()
            .add(_RecordingStage("first"))
            .add(_RecordingStage("second"))
            .add(_RecordingStage("third"))
        )
        ctx = pipeline.step(PipelineContext())
        assert ctx.extras["order"] == ["first", "second", "third"]

    def test_stage_skip_stops_remaining_stages(self):
        pipeline = (
            Pipeline()
            .add(_RecordingStage("before"))
            .add(_SkippingStage())
            .add(_RecordingStage("after"))
        )
        ctx = pipeline.step(PipelineContext())
        assert ctx.extras.get("order") == ["before"]

    def test_stage_can_write_to_context(self):
        pipeline = Pipeline().add(_WritingStage("result", 42))
        ctx = pipeline.step(PipelineContext())
        assert ctx.metrics["result"] == 42

    def test_stage_exception_propagates(self):
        class _BrokenStage(Stage):
            def process(self, ctx):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            Pipeline().add(_BrokenStage()).step(PipelineContext())

    def test_step_returns_context(self):
        ctx_in = PipelineContext()
        ctx_out = Pipeline().add(_RecordingStage("x")).step(ctx_in)
        assert ctx_out is ctx_in


# ── Pipeline lifecycle ────────────────────────────────────────────────────────

class TestPipelineLifecycle:
    def test_initialize_called_on_all_stages(self):
        s1, s2 = _LifecycleStage(), _LifecycleStage()
        pipeline = Pipeline().add(s1).add(s2)
        pipeline.initialize()
        assert s1.initialized and s2.initialized

    def test_teardown_called_on_all_stages(self):
        s1, s2 = _LifecycleStage(), _LifecycleStage()
        pipeline = Pipeline().add(s1).add(s2)
        pipeline.teardown()
        assert s1.torn_down and s2.torn_down

    def test_teardown_continues_after_error(self):
        class _ErrorTeardown(Stage):
            def __init__(self):
                self.torn_down = False
            def teardown(self):
                raise RuntimeError("teardown error")
            def process(self, ctx):
                pass

        s_ok = _LifecycleStage()
        pipeline = Pipeline().add(_ErrorTeardown()).add(s_ok)
        pipeline.teardown()  # must not raise
        assert s_ok.torn_down


# ── Pipeline.run_offline ──────────────────────────────────────────────────────

class TestPipelineRunOffline:
    def test_returns_one_context_per_frame(self):
        pipeline = Pipeline().add(_RecordingStage("x"))
        results = pipeline.run_offline(range(5))
        assert len(results) == 5

    def test_frame_idx_matches_position(self):
        pipeline = Pipeline().add(_RecordingStage("x"))
        results = pipeline.run_offline(range(3))
        assert [r.frame_idx for r in results] == [0, 1, 2]

    def test_input_available_in_extras(self):
        class _ReadInputStage(Stage):
            def process(self, ctx):
                ctx.metrics["seen"] = ctx.extras["input"]

        pipeline = Pipeline().add(_ReadInputStage())
        results = pipeline.run_offline([10, 20, 30])
        assert [r.metrics["seen"] for r in results] == [10, 20, 30]

    def test_on_result_callback_called_per_frame(self):
        seen = []
        pipeline = Pipeline().add(_RecordingStage("x"))
        pipeline.run_offline(range(3), on_result=lambda ctx: seen.append(ctx.frame_idx))
        assert seen == [0, 1, 2]

    def test_lifecycle_called_around_run(self):
        s = _LifecycleStage()
        Pipeline().add(s).run_offline([])
        assert s.initialized and s.torn_down
