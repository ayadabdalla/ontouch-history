"""
RoMa feature matcher — wraps RoMaSession and implements
FeatureMatcherInterface for simple pairwise use.

For interactive use (click UI, draw overlays, push to CoTracker) use
RoMaSession directly from perception.feature_matching.roma_session.
"""
import os
import tempfile
from typing import Any, Optional

import cv2
import numpy as np
import torch

from perception.base import FeatureMatcherInterface


class RoMaMatcher(FeatureMatcherInterface):
    """
    Pairwise dense matcher backed by RoMa (roma_outdoor).

    match(img0, img1) returns all high-certainty correspondences as
    a float32 array [N, 4]: (x0, y0, x1, y1) in pixel coords of the
    *original* image sizes.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        coarse_res: int = 560,
        upsample_W: int = 1152,
        upsample_H: int = 864,
        certainty_threshold: float = 0.02,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.coarse_res = coarse_res
        self.upsample_W = upsample_W
        self.upsample_H = upsample_H
        self.certainty_threshold = certainty_threshold
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from romatch import roma_outdoor
        self._model = roma_outdoor(
            device=self.device,
            coarse_res=self.coarse_res,
            upsample_res=(self.upsample_H, self.upsample_W),
        )

    @torch.inference_mode()
    def match(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Dense match img0 ↔ img1 (BGR or RGB, any size).

        Returns float32 [N, 4] correspondences (x0, y0, x1, y1) in the
        coordinate space of the *input* images.
        """
        self._ensure_loaded()
        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]
        H_out, W_out = self._model.get_output_resolution()
        H_out, W_out = int(H_out), int(W_out)

        with tempfile.TemporaryDirectory() as tmpd:
            pA = os.path.join(tmpd, "A.png")
            pB = os.path.join(tmpd, "B.png")
            cv2.imwrite(pA, cv2.resize(img0, (W_out, H_out)))
            cv2.imwrite(pB, cv2.resize(img1, (W_out, H_out)))
            warp, certainty = self._model.match(pA, pB, device=self.device)

        # Keep A→B half if symmetric output
        if warp.shape[1] == 2 * W_out:
            warp = warp[:, :W_out, :]
            certainty = certainty[:, :W_out]

        # warp: (H,W,4) in [-1,1] coords — (xA,yA,xB,yB)
        cert_prob = torch.sigmoid(torch.as_tensor(certainty))
        mask = cert_prob > self.certainty_threshold
        warp_t = torch.as_tensor(warp)

        coords = warp_t[mask]          # (N, 4)  [-1,1]
        if coords.numel() == 0:
            return np.zeros((0, 4), dtype=np.float32)

        coords_np = coords.cpu().numpy()
        # de-normalize to pixel space of original images
        x0 = (coords_np[:, 0] + 1) / 2 * W0
        y0 = (coords_np[:, 1] + 1) / 2 * H0
        x1 = (coords_np[:, 2] + 1) / 2 * W1
        y1 = (coords_np[:, 3] + 1) / 2 * H1
        return np.stack([x0, y0, x1, y1], axis=1).astype(np.float32)
