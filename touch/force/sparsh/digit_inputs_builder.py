# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import time
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from touch.base import TactileSensorInterface


def _fingerprint(frame: np.ndarray) -> str:
    return hashlib.sha1(frame.tobytes()).hexdigest()


def get_resize_transform(img_size: Tuple[int, int]):
    return transforms.Compose(
        [
            transforms.Resize((img_size[0], img_size[1]), antialias=True),
            transforms.ToTensor(),
        ]
    )


def enhance_image(img, brightness=255, contrast=127):
    brightness = int((brightness - 0) * (255 - (-255)) / (510 - 0) + (-255))
    contrast = int((contrast - 0) * (127 - (-127)) / (254 - 0) + (-127))
    cal = img
    if brightness != 0:
        shadow = brightness if brightness > 0 else 0
        max_ = 255 if brightness > 0 else 255 + brightness
        cal = cv2.addWeighted(img, (max_ - shadow) / 255, img, 0, shadow)
    if contrast != 0:
        alpha = float(131 * (contrast + 127)) / (127 * (131 - contrast))
        gamma = 127 * (1 - alpha)
        cal = cv2.addWeighted(cal, alpha, cal, 0, gamma)
    return cal


def load_sample(img, img_bg=None, enhance=False):
    if img_bg is not None:
        img = compute_diff(img, img_bg, offset=0.5)
    if enhance:
        img = enhance_image(img, brightness=280, contrast=200)
    return Image.fromarray(img).convert("RGB")


def compute_diff(img1, img2, offset=0.0):
    diff = np.int32(img1) - np.int32(img2)
    diff = np.clip(diff / 255.0 + offset, 0.0, 1.0)
    return np.uint8(diff * 255.0)


class SparshInputBuilder:
    """
    Sliding-window tactile input builder for Sparsh force estimation.

    Maintains a fixed-length frame buffer and converts raw sensor frames
    into model-ready tensors via background subtraction and resizing.
    Background is captured at construction time unless provided explicitly.
    """

    _VALID_FORMATS = {"video", "concat_ch_img", "single_image"}

    def __init__(
        self,
        sensor: TactileSensorInterface,
        img_size: Tuple[int, int] = (224, 224),
        num_frames: int = 2,
        frame_stride: int = 5,
        out_format: str = "concat_ch_img",
        enhance: bool = False,
        bg: Optional[np.ndarray] = None,
        stale_after: float = 1.0,
    ):
        """
        Args:
            sensor: Tactile sensor to read frames from.
            img_size: (H, W) target size for model inputs.
            num_frames: Frames concatenated along the channel axis (ignored
                when out_format="single_image").
            frame_stride: Spacing between sampled frames in the buffer.
            out_format: "concat_ch_img" (default), "single_image", or "video".
            enhance: Apply contrast/brightness enhancement on the diff image.
            bg: Pre-captured background frame. If None, one frame is captured
                from the sensor at construction time.
            stale_after: Seconds of byte-identical frames before is_stale()
                reports True. Catches a dead sensor even when the transport
                keeps delivering messages/sequence numbers on a frozen image
                (e.g. DigitSensor's capture thread re-publishing its last
                cached frame while it reconnects in the background, or a
                RemoteDigitSensor whose server-side sensor went the same way —
                neither surfaces as a missing frame).
        """
        if out_format not in self._VALID_FORMATS:
            raise ValueError(
                f"out_format must be one of {self._VALID_FORMATS}, got {out_format!r}"
            )

        self._sensor = sensor
        self.enhance = enhance
        self.out_format = out_format

        self.num_frames = 1 if out_format == "single_image" else num_frames
        self.frames_concat_idx = np.arange(0, self.num_frames * frame_stride, frame_stride)

        self.img_sz = img_size
        self.transform_resize = get_resize_transform(img_size)
        self.tactile_window: deque = deque(maxlen=6)

        self._stale_after = stale_after
        self._last_fp: Optional[str] = None
        self._last_change_t: float = time.monotonic()

        # Capture background before filling the window so that background
        # subtraction in _build_tensors uses a clean no-contact reference.
        self.bg = bg if bg is not None else self.get_image()

        # Pre-fill the sliding window so _build_tensors can always index it.
        while len(self.tactile_window) < self.tactile_window.maxlen:
            self.get_image()

    # -- Liveness ---------------------------------------------------------------

    def _update_liveness(self, frame: np.ndarray) -> None:
        fp = _fingerprint(frame)
        now = time.monotonic()
        if fp != self._last_fp:
            self._last_fp = fp
            self._last_change_t = now

    def is_stale(self) -> bool:
        """True if the last frame content hasn't changed in over stale_after seconds."""
        return (time.monotonic() - self._last_change_t) > self._stale_after

    # -- Image capture --------------------------------------------------------

    def _process_image(self, img: np.ndarray) -> np.ndarray:
        """Sparsh-specific normalisation: BGR→RGB, portrait orientation, 4:3 crop."""
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        if h < w:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        h, w, _ = img.shape
        r = 4 / 3
        if h / w != r:
            h2 = int(h / r)
            img = img[int((h - h2) / 2):int((h + h2) / 2), :]
        return img

    def get_image(self) -> np.ndarray:
        """Capture one frame, process it, and append it to the sliding window."""
        img = self._process_image(self._sensor.get_frame())
        self.tactile_window.append(img)
        self._update_liveness(img)
        return img

    # -- Model inputs ---------------------------------------------------------

    def get_model_inputs(self) -> dict:
        """
        Returns:
            "image":               [C*num_frames, H, W] float — diff frames concatenated
            "image_bg":            [C*2, H, W] float — current + background channel
            "current_image_color": [H, W, 3] uint8  — raw latest frame (for display)
        """
        img = self.get_image()
        images, images_bg = self._build_tensors(add_bg=True)
        return {
            "image": images,
            "image_bg": images_bg,
            "current_image_color": img,
        }

    def _build_tensors(self, add_bg: bool = False):
        sample_images = []
        for i in self.frames_concat_idx[::-1]:
            pil = load_sample(self.tactile_window[i], self.bg, self.enhance)
            sample_images.append(self.transform_resize(pil))
        output = torch.cat(sample_images, dim=0)

        output_bg = None
        if add_bg:
            bg_pil = load_sample(self.bg, self.bg)
            bg_t = self.transform_resize(bg_pil)
            output_bg = torch.cat([sample_images[0], bg_t], dim=0)

        return output, output_bg
