"""
Concrete Stage implementations for the ontouch pipeline.

These are thin wrappers — they delegate to the domain classes in
vision/, perception/, and tactile/.  The goal is to make the 6-stage
pipeline in run_d2t_static_grasping_evaluation.py reusable without
copy-pasting.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from pipeline.base import Stage, PipelineContext, StageSkip
from hardware.cameras.base import CameraInterface
from perception.base import StreamingSegmenterInterface, PoseTrackerInterface


# ── Stage 1: Capture ─────────────────────────────────────────────────────────

class CaptureStage(Stage):
    """
    Grab an aligned RGB-D frame from a CameraInterface.

    Writes: ctx.color, ctx.depth, ctx.depth_scale
    Raises: StageSkip if the camera returns None.
    """

    def __init__(self, camera: CameraInterface) -> None:
        self._camera = camera

    def process(self, ctx: PipelineContext) -> None:
        color, depth, depth_scale = self._camera.get_aligned_rgbd()
        if color is None or depth is None:
            raise StageSkip
        ctx.color = color
        ctx.depth = depth
        ctx.depth_scale = depth_scale or 1.0


# ── Stage 2: Segment ─────────────────────────────────────────────────────────

class SegmentStage(Stage):
    """
    Run a streaming segmenter to produce a binary object mask.

    Writes: ctx.mask
    Raises: StageSkip if mask is None.
    """

    def __init__(self, segmenter: StreamingSegmenterInterface) -> None:
        self._segmenter = segmenter
        self._initialized = False

    def process(self, ctx: PipelineContext) -> None:
        if ctx.color is None:
            raise StageSkip
        if not self._initialized:
            # first frame — initialize() is called by the user with a prompt
            # before run(); subsequent frames go through update()
            self._initialized = True
        mask = self._segmenter.update(ctx.color)
        if mask is None:
            raise StageSkip
        ctx.mask = mask


# ── Stage 3: Pose ─────────────────────────────────────────────────────────────

class PoseStage(Stage):
    """
    Run ICP / FPFH+ICP to refine the object pose against a known target.

    Expects ctx.extras["source_pcd"] to be set by an upstream stage
    (e.g. a custom SAM3D or depth-to-PCD conversion stage).

    Writes: ctx.pose (4×4 float32)
    """

    def __init__(self, tracker: PoseTrackerInterface) -> None:
        self._tracker = tracker

    def process(self, ctx: PipelineContext) -> None:
        pcd = ctx.extras.get("source_pcd")
        if pcd is None:
            raise StageSkip
        result = self._tracker.update(pcd)
        # SingleObjectPoseTracker returns (pose, src, tgt, metrics)
        if isinstance(result, tuple):
            pose, _, _, metrics = result
            ctx.metrics.update(metrics)
        else:
            pose = result
        ctx.pose = pose


# ── Stage 4: Render ───────────────────────────────────────────────────────────

class RenderStage(Stage):
    """
    Render contact depth patches for each tactile sensor given the current pose.

    Delegates to a renderer object that implements::

        renderer.render(pose: np.ndarray) -> Dict[str, np.ndarray]
            # keys = sensor names, values = depth patch arrays

    Writes: ctx.depth_patches
    """

    def __init__(self, renderer: Any) -> None:
        self._renderer = renderer

    def process(self, ctx: PipelineContext) -> None:
        if ctx.pose is None:
            raise StageSkip
        patches = self._renderer.render(ctx.pose)
        if not patches:
            raise StageSkip
        ctx.depth_patches = patches


# ── Stage 5: Predict ──────────────────────────────────────────────────────────

class PredictStage(Stage):
    """
    Run the Depth-to-Touch (D2T) UNet model on each depth patch.

    Expects a model object implementing::

        model.predict_numpy(depth: np.ndarray) -> np.ndarray  # [H, W, 3] uint8

    Writes: ctx.tactile_frames (same keys as ctx.depth_patches)
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    def process(self, ctx: PipelineContext) -> None:
        if not ctx.depth_patches:
            raise StageSkip
        ctx.tactile_frames = {
            name: self._model.predict_numpy(patch)
            for name, patch in ctx.depth_patches.items()
        }


# ── Stage 6: Control ──────────────────────────────────────────────────────────

class ControlStage(Stage):
    """
    Estimate contact forces from predicted tactile frames and emit a control signal.

    Expects a force controller implementing::

        controller.estimate(tactile_frames: Dict[str, np.ndarray]) -> np.ndarray

    Writes: ctx.force
    """

    def __init__(self, controller: Any) -> None:
        self._controller = controller

    def process(self, ctx: PipelineContext) -> None:
        if not ctx.tactile_frames:
            raise StageSkip
        ctx.force = self._controller.estimate(ctx.tactile_frames)


# ── Utility stages ────────────────────────────────────────────────────────────

class LogStage(Stage):
    """
    Print a summary line after each frame (non-blocking, no StageSkip).
    Insert anywhere in the chain.
    """

    def __init__(self, every_n: int = 10) -> None:
        self._every_n = every_n

    def process(self, ctx: PipelineContext) -> None:
        if ctx.frame_idx % self._every_n == 0:
            pose_ok = ctx.pose is not None
            force_ok = ctx.force is not None
            patches = list(ctx.depth_patches.keys())
            print(
                f"[frame {ctx.frame_idx:06d}] "
                f"pose={'ok' if pose_ok else '--'} "
                f"patches={patches} "
                f"force={'ok' if force_ok else '--'} "
                f"metrics={ctx.metrics}"
            )


class RecordStage(Stage):
    """
    Accumulate per-frame snapshots for later analysis.

    Access via RecordStage.records after run().
    """

    def __init__(self) -> None:
        self.records: list = []

    def process(self, ctx: PipelineContext) -> None:
        self.records.append({
            "frame_idx": ctx.frame_idx,
            "timestamp": ctx.timestamp,
            "pose": ctx.pose.copy() if ctx.pose is not None else None,
            "force": ctx.force.copy() if ctx.force is not None else None,
            "metrics": dict(ctx.metrics),
        })
