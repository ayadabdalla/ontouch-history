import cv2
import os
import shutil
import tempfile
import numpy as np
import torch
from typing import Any, List, Optional, Tuple

from sam3.model_builder import build_sam3_video_predictor
from perception.base import StreamingSegmenterInterface


class SAM3Segmentator(StreamingSegmenterInterface):
    """
    Streaming SAM3 segmentator driven by a text prompt.

    SAM3 needs a directory of frames; we maintain a temp dir internally.
    """

    def __init__(self, text_prompt: str = "object"):
        self.text_prompt = text_prompt
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.video_predictor = None
        self.session_id: Optional[str] = None
        self.last_mask: Optional[np.ndarray] = None
        self.current_frame_idx = 0
        self._temp_dir: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            self.video_predictor = build_sam3_video_predictor()
            print(f"SAM3 initialized on {self.device}")
        except Exception as e:
            print(f"Failed to initialize SAM3: {e}")

    # ── StreamingSegmenterInterface ──────────────────────────────────────────

    def initialize(
        self,
        frame: np.ndarray,
        text_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Load first frame and start a SAM3 session with the text prompt."""
        if text_prompt is not None:
            self.text_prompt = text_prompt
        self._cleanup_temp_dir()
        self.current_frame_idx = 0
        self._save_frame(frame)
        try:
            resp = self.video_predictor.handle_request(
                {"type": "start_session", "resource_path": self._temp_dir}
            )
            self.session_id = resp["session_id"]
            resp = self.video_predictor.handle_request(
                {"type": "add_prompt", "session_id": self.session_id,
                 "frame_index": 0, "text": self.text_prompt}
            )
            if "outputs" in resp and "out_binary_masks" in resp["outputs"]:
                self.last_mask = resp["outputs"]["out_binary_masks"][0].astype(np.uint8)
            self.current_frame_idx = 1
        except Exception as e:
            print(f"SAM3 session start failed: {e}")
            self.session_id = None

    def update(self, frame: np.ndarray, **kwargs: Any) -> Optional[np.ndarray]:
        """Track next frame; returns binary mask [H, W] uint8 or None."""
        if self.video_predictor is None or self.session_id is None:
            return None
        self._save_frame(frame)
        try:
            self.video_predictor.handle_request(
                {"type": "close_session", "session_id": self.session_id}
            )
            resp = self.video_predictor.handle_request(
                {"type": "start_session", "resource_path": self._temp_dir}
            )
            self.session_id = resp["session_id"]
            self.video_predictor.handle_request(
                {"type": "add_prompt", "session_id": self.session_id,
                 "frame_index": 0, "text": self.text_prompt}
            )
            outputs_per_frame = {}
            for resp in self.video_predictor.handle_stream_request(
                {"type": "propagate_in_video", "session_id": self.session_id}
            ):
                outputs_per_frame[resp["frame_index"]] = resp["outputs"]
            out = outputs_per_frame.get(self.current_frame_idx, {})
            self.last_mask = (
                out["out_binary_masks"][0].astype(np.uint8)
                if "out_binary_masks" in out else None
            )
        except Exception as e:
            print(f"SAM3 update failed: {e}")
            self.last_mask = None
        self.current_frame_idx += 1
        return self.last_mask

    def reset(self) -> None:
        self._close_session()
        self._cleanup_temp_dir()
        self.last_mask = None
        self.current_frame_idx = 0

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _ensure_temp_dir(self) -> str:
        if self._temp_dir is None:
            self._temp_dir = tempfile.mkdtemp(prefix="sam3_frames_")
        return self._temp_dir

    def _save_frame(self, frame: np.ndarray) -> None:
        path = os.path.join(self._ensure_temp_dir(), f"frame_{self.current_frame_idx:06d}.png")
        cv2.imwrite(path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def _close_session(self) -> None:
        if self.session_id is not None and self.video_predictor is not None:
            try:
                self.video_predictor.handle_request(
                    {"type": "close_session", "session_id": self.session_id}
                )
            except Exception:
                pass
            self.session_id = None

    def _cleanup_temp_dir(self) -> None:
        if self._temp_dir and os.path.exists(self._temp_dir):
            try:
                shutil.rmtree(self._temp_dir)
            except Exception:
                pass
        self._temp_dir = None

    def overlay(self, frame: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, Tuple[int, int]]:
        if self.last_mask is None:
            return frame.copy(), (0, 0)
        mask_uint8 = (self.last_mask.squeeze() * 255).astype(np.uint8)
        color_mask = np.zeros_like(frame, dtype=np.uint8)
        for c, v in enumerate((255, 200, 100)):
            color_mask[:, :, c] = np.where(mask_uint8 > 0, v, 0)
        out = cv2.addWeighted(frame.copy(), 1.0, color_mask, alpha, 0)
        M = cv2.moments(mask_uint8)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        else:
            cx, cy = 0, 0
        return out, (cx, cy)

    def __del__(self) -> None:
        self._close_session()
        self._cleanup_temp_dir()
