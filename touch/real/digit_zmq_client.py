from __future__ import annotations

import struct
import threading
import time
from typing import Optional

import cv2
import numpy as np
import zmq

from touch.base import TactileSensorInterface
from touch.preprocessing.base import PreprocessingInterface

_DEFAULT_PORT = 9100


class RemoteDigitSensor(TactileSensorInterface):
    """
    Drop-in replacement for DigitSensor when the sensor is on a remote machine.

    The remote machine runs touch/real/scripts/digit_zmq_server.py. Each
    get_frame() call sends a REQ to the server's REP socket (port+1) and
    returns the server's current frame — always fresh, zero buffering lag.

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
        first_frame_timeout: float = 5.0,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._host = host
        self._pub_port = port
        self._rep_port = port + 1
        self._jpeg_quality = jpeg_quality
        self._first_frame_timeout = first_frame_timeout

        self._ctx = zmq.Context()
        self._req: Optional[zmq.Socket] = None
        self._req_lock = threading.Lock()
        self._serial: Optional[str] = None
        self._cached_seq: int = -1

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        self._req = self._ctx.socket(zmq.REQ)
        self._req.setsockopt(zmq.RCVTIMEO, 5000)
        self._req.connect(f"tcp://{self._host}:{self._rep_port}")

        self._req.send_json({"cmd": "ping"})
        try:
            resp = self._req.recv_json()
        except zmq.error.Again:
            raise RuntimeError(
                f"DIGIT ZMQ server at {self._host}:{self._rep_port} did not respond — "
                "check that digit_zmq_server.py is running."
            )
        if not resp.get("ok"):
            raise RuntimeError(
                f"DIGIT ZMQ server at {self._host}:{self._rep_port} returned unexpected ping response."
            )

        self._req.send_json({"cmd": "get_serial"})
        try:
            self._serial = self._req.recv_json().get("serial")
        except zmq.error.Again:
            raise RuntimeError(
                f"DIGIT ZMQ server at {self._host}:{self._rep_port} timed out on get_serial."
            )

    def disconnect(self) -> None:
        if self._req is not None:
            self._req.close(linger=0)
            self._req = None
        self._ctx.term()

    def _get_raw_frame(self) -> np.ndarray:
        deadline = time.monotonic() + self._first_frame_timeout
        while True:
            with self._req_lock:
                try:
                    self._req.send_json({"cmd": "get_frame"})
                    parts = self._req.recv_multipart()
                except zmq.error.Again:
                    raise RuntimeError(
                        f"DIGIT ZMQ server at {self._host} did not respond to get_frame"
                    )
            if len(parts) >= 3 and parts[0] == b"ok":
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for first frame from DIGIT ZMQ server at {self._host}"
                )
            time.sleep(0.01)
        seq = struct.unpack("!I", parts[1])[0]
        buf = np.frombuffer(parts[2], dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("JPEG decode failed")
        self._cached_seq = seq
        return frame

    def get_serial(self) -> str:
        return self._serial or ""

    @property
    def frame_seq(self) -> int:
        """Sequence number of the most recently received frame (-1 before first)."""
        return self._cached_seq

    # ── extras ────────────────────────────────────────────────────────────────

    def set_intensity_rgb(self, r: int, g: int, b: int) -> None:
        if self._req is None:
            raise RuntimeError("Not connected")
        with self._req_lock:
            self._req.send_json({"cmd": "set_intensity", "r": r, "g": g, "b": b})
            resp = self._req.recv_json()
        if "error" in resp:
            raise RuntimeError(resp["error"])

    def ping(self) -> bool:
        try:
            if self._req is None:
                return False
            with self._req_lock:
                self._req.send_json({"cmd": "ping"})
                return bool(self._req.recv_json().get("ok"))
        except Exception:
            return False
