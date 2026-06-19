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

    The remote machine runs touch/real/scripts/digit_zmq_server.py. Frames
    arrive over ZMQ PUB/SUB; control uses ZMQ REQ/REP on port+1.

    A background thread receives frames continuously with CONFLATE=1 so
    get_frame() always returns the freshest frame without a network round trip.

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
        self._serial: Optional[str] = None

        self._lock = threading.Lock()
        self._cached: Optional[np.ndarray] = None
        self._cached_seq: int = -1
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        self._req = self._ctx.socket(zmq.REQ)
        self._req.setsockopt(zmq.RCVTIMEO, 5000)
        self._req.connect(f"tcp://{self._host}:{self._rep_port}")

        self._req.send_json({"cmd": "ping"})
        if not self._req.recv_json().get("ok"):
            raise RuntimeError(
                f"DIGIT ZMQ server at {self._host}:{self._rep_port} did not respond — "
                "check that digit_zmq_server.py is running."
            )

        self._req.send_json({"cmd": "get_serial"})
        self._serial = self._req.recv_json().get("serial")

        self._running = True
        self._thread = threading.Thread(
            target=self._sub_loop, name="digit-zmq-sub", daemon=True
        )
        self._thread.start()

    def disconnect(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._req is not None:
            self._req.close(linger=0)
            self._req = None
        self._ctx.term()

    def _get_raw_frame(self) -> np.ndarray:
        deadline = time.monotonic() + self._first_frame_timeout
        while True:
            with self._lock:
                if self._cached is not None:
                    return self._cached.copy()
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for first frame from DIGIT ZMQ server at {self._host}"
                )
            time.sleep(0.002)

    def get_serial(self) -> str:
        return self._serial or ""

    @property
    def frame_seq(self) -> int:
        """Sequence number of the most recently received frame (-1 before first)."""
        return self._cached_seq

    # ── subscriber thread ─────────────────────────────────────────────────────

    def _sub_loop(self) -> None:
        sub = self._ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.CONFLATE, 1)  # keep only the freshest frame; never backlog
        sub.setsockopt_string(zmq.SUBSCRIBE, "digit")
        sub.connect(f"tcp://{self._host}:{self._pub_port}")
        try:
            while self._running:
                if not sub.poll(timeout=200):
                    continue
                try:
                    msg = sub.recv()  # single frame: topic(5) + seq(4) + jpeg
                except zmq.ZMQError:
                    break
                seq = struct.unpack("!I", msg[5:9])[0]
                buf = np.frombuffer(msg[9:], dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is not None:
                    with self._lock:
                        self._cached = frame
                        self._cached_seq = seq
        finally:
            sub.close(linger=0)

    # ── extras ────────────────────────────────────────────────────────────────

    def set_intensity_rgb(self, r: int, g: int, b: int) -> None:
        if self._req is None:
            raise RuntimeError("Not connected")
        self._req.send_json({"cmd": "set_intensity", "r": r, "g": g, "b": b})
        resp = self._req.recv_json()
        if "error" in resp:
            raise RuntimeError(resp["error"])

    def ping(self) -> bool:
        try:
            if self._req is None:
                return False
            self._req.send_json({"cmd": "ping"})
            return bool(self._req.recv_json().get("ok"))
        except Exception:
            return False
