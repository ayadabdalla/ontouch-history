from __future__ import annotations

import xmlrpc.client
from typing import Optional

import cv2
import numpy as np

from touch.base import TactileSensorInterface
from touch.preprocessing.base import PreprocessingInterface

_DEFAULT_PORT = 9100


class RemoteDigitSensor(TactileSensorInterface):
    """
    Drop-in replacement for DigitSensor when the sensor is on a remote machine.

    The remote machine runs touch/real/scripts/digit_rpc_server.py, which owns
    the USB connection and streams frames. This client fetches them over XML-RPC.

    Usage:
        sensor = RemoteDigitSensor(host="192.168.1.10", port=9100)
        sensor.connect()
        frame = sensor.get_frame()   # np.ndarray same as local DigitSensor
    """

    def __init__(
        self,
        host: str,
        port: int = _DEFAULT_PORT,
        preprocessing: Optional[PreprocessingInterface] = None,
        jpeg_quality: int = 85,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._url = f"http://{host}:{port}/RPC2"
        self._proxy = xmlrpc.client.ServerProxy(self._url, allow_none=True)
        self._serial: Optional[str] = None
        self._jpeg_quality = jpeg_quality

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        """Lightweight handshake — confirms the server is reachable and caches the serial.

        The server connects to the physical sensor at startup; this method does
        NOT trigger a server-side reconnect (which would cause a USB reconnect
        cycle on an already-streaming sensor).
        """
        if not self.ping():
            raise RuntimeError(
                f"Cannot reach DIGIT RPC server at {self._url} — "
                "check that digit_rpc_server.py is running."
            )
        self._serial = self._proxy.get_serial()

    def disconnect(self) -> None:
        try:
            self._proxy.disconnect()
        except Exception:
            pass

    def _get_raw_frame(self) -> np.ndarray:
        result = self._proxy.get_frame_jpeg(self._jpeg_quality)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"Remote get_frame failed: {result['error']}")
        buf = np.frombuffer(result["data"].data, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def get_serial(self) -> str:
        if self._serial is None:
            self._serial = self._proxy.get_serial()
        return self._serial

    # ── extras ───────────────────────────────────────────────────────────────

    def ping(self) -> bool:
        """Return True if the server is reachable."""
        try:
            return bool(self._proxy.ping())
        except Exception:
            return False
