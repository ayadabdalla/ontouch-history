"""
MockDigitSensor — simulation replacement for DigitSensor that serves
Tacto-rendered images instead of reading from USB hardware.

Implements TactileSensorInterface so it can be used anywhere a real
DigitSensor is expected.

Usage:
    mock = MockDigitSensor("MOCK_LEFT", width=320, height=240)
    mock.connect()
    mock.update_frame(tacto_bgr_image)   # push a new Tacto render
    frame = mock.get_frame()             # returns the latest image
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from touch.base import TactileSensorInterface
from touch.preprocessing.base import PreprocessingInterface


class MockDigitSensor(TactileSensorInterface):
    """
    Simulated DIGIT sensor backed by Tacto-rendered images.

    Call update_frame(bgr) each iteration to push a new render.
    get_frame() returns the latest image — no USB device required.
    """

    # Match digit_interface.Digit class constants so Sparsh config code works
    STREAMS = {
        "VGA":  {"resolution": {"width": 640, "height": 480}, "fps": {"30fps": 30, "15fps": 15}},
        "QVGA": {"resolution": {"width": 320, "height": 240}, "fps": {"60fps": 60, "30fps": 30}},
    }
    LIGHTING_MIN = 0
    LIGHTING_MAX = 15

    def __init__(
        self,
        serial: str = "MOCK_0000",
        name: Optional[str] = None,
        width: int = 320,
        height: int = 240,
        preprocessing: Optional[PreprocessingInterface] = None,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._serial = serial
        self._name = name or f"MockDigit_{serial}"
        self._width = width
        self._height = height
        self._lock = threading.Lock()
        # Gray "no contact" seed so Sparsh warmup has something to return
        self._frame: np.ndarray = np.ones((height, width, 3), dtype=np.uint8) * 127

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def _get_raw_frame(self) -> np.ndarray:
        with self._lock:
            return self._frame.copy()

    def get_serial(self) -> str:
        return self._serial

    # ── Simulation-specific ───────────────────────────────────────────────────

    def update_frame(self, bgr_image: np.ndarray) -> None:
        """Push a new Tacto-rendered frame into the mock sensor."""
        if bgr_image.shape[:2] != (self._height, self._width):
            bgr_image = cv2.resize(bgr_image, (self._width, self._height))
        with self._lock:
            self._frame = bgr_image.copy()

    # ── Digit API compatibility (used by Sparsh config code) ─────────────────

    def set_intensity(self, intensity: int) -> int:
        return intensity

    def set_resolution(self, resolution: dict) -> None:
        if "width" in resolution and "height" in resolution:
            self._width, self._height = resolution["width"], resolution["height"]
        elif "resolution" in resolution:
            self._width = resolution["resolution"]["width"]
            self._height = resolution["resolution"]["height"]

    def set_fps(self, fps: int) -> None:
        pass

    def info(self) -> str:
        return f"MockDigitSensor(serial={self._serial}, res={self._width}x{self._height})"
