"""
Pipeline scaffolding — Pipes-and-Filters pattern (POSA Vol.1).

Typical data flow:
    CaptureStage → SegmentStage → PoseStage → RenderStage → PredictStage → ControlStage

Each Stage reads from and writes to a shared PipelineContext.  Stages signal
"skip this frame but keep running" by raising StageSkip.  Fatal errors raise
normally and are caught by Pipeline.run().
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np


# ── Sentinel ─────────────────────────────────────────────────────────────────

class StageSkip(Exception):
    """
    Raised inside Stage.process() to abort the current frame without
    stopping the pipeline.  Equivalent to a 'continue' in the run loop.
    """


# ── Context ───────────────────────────────────────────────────────────────────

@dataclass
class PipelineContext:
    """
    Shared data bag passed through every stage in one pipeline tick.

    Typed slots cover the canonical ontouch data flow:
        capture → segment → pose → render → predict → control

    Anything stage-specific goes in extras.
    """
    # ── Frame identity ────────────────────────────────────────────────────────
    frame_idx: int = 0
    timestamp: float = field(default_factory=time.time)

    # ── Capture stage outputs ─────────────────────────────────────────────────
    color: Optional[np.ndarray] = None        # [H, W, 3] BGR uint8
    depth: Optional[np.ndarray] = None        # [H, W] float32 or uint16
    depth_scale: float = 1.0                  # depth units per metre
    mask: Optional[np.ndarray] = None         # [H, W] uint8 binary

    # ── Pose stage outputs ────────────────────────────────────────────────────
    pose: Optional[np.ndarray] = None         # 4×4 float32 (object→robot frame)

    # ── Render stage outputs ──────────────────────────────────────────────────
    # Keyed by sensor name, e.g. {"left": depth_patch_np, "right": ...}
    depth_patches: Dict[str, np.ndarray] = field(default_factory=dict)

    # ── Predict stage outputs ─────────────────────────────────────────────────
    # Keyed by sensor name — predicted tactile frames from the D2T model
    tactile_frames: Dict[str, np.ndarray] = field(default_factory=dict)

    # ── Control stage outputs ─────────────────────────────────────────────────
    force: Optional[np.ndarray] = None        # [6,] wrench or [3,] force

    # ── Diagnostics ───────────────────────────────────────────────────────────
    metrics: Dict[str, Any] = field(default_factory=dict)

    # ── Escape hatch for stage-specific data ──────────────────────────────────
    extras: Dict[str, Any] = field(default_factory=dict)

    def reset(self) -> "PipelineContext":
        """Clear per-frame data; keep frame_idx and increment it."""
        self.frame_idx += 1
        self.timestamp = time.time()
        self.color = None
        self.depth = None
        self.depth_scale = 1.0
        self.mask = None
        self.pose = None
        self.depth_patches = {}
        self.tactile_frames = {}
        self.force = None
        self.metrics = {}
        self.extras = {}
        return self


# ── Stage ABC ─────────────────────────────────────────────────────────────────

class Stage(ABC):
    """
    A single processing step in a Pipeline.

    Stages communicate exclusively via PipelineContext — they must not
    hold references to other stages or call them directly.
    """

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        """Called once before the pipeline run loop starts."""

    def teardown(self) -> None:
        """Called once after the run loop exits (even on error)."""

    @abstractmethod
    def process(self, ctx: PipelineContext) -> None:
        """
        Execute this stage for one frame.

        Reads from ctx, writes results back to ctx.
        Raise StageSkip to abort this frame and continue the loop.
        """
        ...


# ── Pipeline ──────────────────────────────────────────────────────────────────

class Pipeline:
    """
    Ordered sequence of Stages executed once per frame.

    Usage (online)::

        pipeline = (
            Pipeline()
            .add(CaptureStage(camera))
            .add(SegmentStage(segmenter))
            .add(PoseStage(tracker))
            .add(RenderStage(renderer))
            .add(PredictStage(model))
        )
        pipeline.run(target_fps=10)

    Usage (offline)::

        pipeline.run_offline(frames, on_result=save_fn)
    """

    def __init__(self) -> None:
        self._stages: List[Stage] = []

    def add(self, stage: Stage) -> "Pipeline":
        """Append a stage and return self for chaining."""
        self._stages.append(stage)
        return self

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        for stage in self._stages:
            stage.initialize()

    def teardown(self) -> None:
        for stage in reversed(self._stages):
            try:
                stage.teardown()
            except Exception as e:
                print(f"[Pipeline] teardown error in {stage.name}: {e}")

    # ── execution ─────────────────────────────────────────────────────────────

    def step(self, ctx: PipelineContext) -> PipelineContext:
        """
        Run all stages for one frame.

        Returns ctx (possibly partially filled if a stage raised StageSkip).
        """
        for stage in self._stages:
            try:
                stage.process(ctx)
            except StageSkip:
                break
            except Exception:
                raise
        return ctx

    def run(
        self,
        target_fps: float = 10.0,
        duration_sec: Optional[float] = None,
        on_frame: Optional[Callable[[PipelineContext], None]] = None,
    ) -> None:
        """
        Online run loop.  Blocks until Ctrl-C or duration_sec elapses.

        Args:
            target_fps:   Maximum frame rate.
            duration_sec: Stop after this many seconds (None = run forever).
            on_frame:     Optional callback invoked after each successful step.
        """
        ctx = PipelineContext()
        self.initialize()
        start = time.time()
        try:
            while True:
                tick = time.time()
                if duration_sec is not None and (tick - start) > duration_sec:
                    break

                try:
                    self.step(ctx)
                    if on_frame is not None:
                        on_frame(ctx)
                except StageSkip:
                    pass
                except Exception as e:
                    print(f"[Pipeline] frame {ctx.frame_idx} error: {e}")

                ctx.reset()

                # rate-limit
                elapsed = time.time() - tick
                spare = (1.0 / target_fps) - elapsed
                if spare > 0:
                    time.sleep(spare)

        except KeyboardInterrupt:
            print("\n[Pipeline] interrupted.")
        finally:
            self.teardown()

    def run_offline(
        self,
        frames: Sequence[Any],
        on_result: Optional[Callable[[PipelineContext], None]] = None,
    ) -> List[PipelineContext]:
        """
        Offline batch run over a pre-loaded sequence of frames.

        Each element of *frames* is placed in ctx.extras["input"] before the
        first stage runs.  Stages that want the raw input read it from there.

        Args:
            frames:    Iterable of frame data (numpy arrays, dicts, paths, …).
            on_result: Optional callback per completed frame.

        Returns:
            List of PipelineContext snapshots, one per frame.
        """
        self.initialize()
        results: List[PipelineContext] = []
        try:
            for idx, frame in enumerate(frames):
                ctx = PipelineContext(frame_idx=idx)
                ctx.extras["input"] = frame
                try:
                    self.step(ctx)
                    if on_result is not None:
                        on_result(ctx)
                    results.append(ctx)
                except StageSkip:
                    pass
                except Exception as e:
                    print(f"[Pipeline] offline frame {idx} error: {e}")
        finally:
            self.teardown()
        return results
