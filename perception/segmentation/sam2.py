import cv2
import numpy as np
import torch
from typing import Any, List, Optional, Tuple

from sam2.build_sam import build_sam2_camera_predictor
from perception.base import StreamingSegmenterInterface


class SAM2Segmentator(StreamingSegmenterInterface):
    """Streaming SAM2 segmentator with light-blue overlay and centroid tracking."""

    def __init__(self, model_cfg: str = "sam2_hiera_large.yaml", checkpoint_path: str = None):
        self.model_cfg = model_cfg
        self.checkpoint_path = checkpoint_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.video_predictor = None
        self.last_mask: Optional[np.ndarray] = None
        self.current_frame_idx = 0
        self._load_model()

    def _load_model(self) -> None:
        try:
            self.video_predictor = build_sam2_camera_predictor(
                self.model_cfg, self.checkpoint_path, device=self.device
            )
            print(f"SAM2 initialized on {self.device}")
        except Exception as e:
            print(f"Failed to initialize SAM2: {e}")

    # ── StreamingSegmenterInterface ──────────────────────────────────────────

    def initialize(
        self,
        frame: np.ndarray,
        points: Optional[List[Tuple[int, int]]] = None,
        labels: Optional[List[int]] = None,
        obj_id: int = 1,
        **kwargs: Any,
    ) -> None:
        """Load first frame and add a point prompt."""
        self.current_frame_idx = 0
        self.video_predictor.load_first_frame(frame)
        if points is not None:
            self.video_predictor.add_new_prompt(
                frame_idx=self.current_frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels or [1] * len(points),
            )
        self.current_frame_idx += 1

    def update(self, frame: np.ndarray, obj_id: int = 1, **kwargs: Any) -> Optional[np.ndarray]:
        """Track the next frame; returns the binary mask [H, W] uint8 or None."""
        if self.video_predictor is None:
            return None
        self.current_frame_idx += 1
        _, masks = self.video_predictor.track(frame)
        mask_logits = masks[0]
        if mask_logits is None:
            self.last_mask = None
            return None
        mask_bin = (torch.sigmoid(mask_logits) > 0.5).to(torch.uint8)
        self.last_mask = mask_bin.cpu().numpy().squeeze()
        return self.last_mask

    def reset(self) -> None:
        self.last_mask = None
        self.current_frame_idx = 0

    # ── Convenience helpers ──────────────────────────────────────────────────

    def overlay(self, frame: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Overlay last mask on frame with centroid marker."""
        if self.last_mask is None:
            return frame.copy(), (0, 0)
        mask_uint8 = (self.last_mask * 255).astype(np.uint8)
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

    def get_best_mask(self) -> Optional[np.ndarray]:
        return self.last_mask
