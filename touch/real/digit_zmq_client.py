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
_TOPIC = b"digit"
_TOPIC_LEN = len(_TOPIC)
# wire: _TOPIC (5 B) + struct.pack("!Id", seq, wall_time) (12 B) + jpeg
_HDR_FMT = "!Id"
_HDR_SIZE = struct.calcsize(_HDR_FMT)   # 12
_MSG_MIN  = _TOPIC_LEN + _HDR_SIZE      # 17


class RemoteDigitSensor(TactileSensorInterface):
    """
    Drop-in replacement for DigitSensor when the sensor is on a remote machine.

    The remote machine runs touch/real/scripts/digit_zmq_server.py.

    Frame transport: ZMQ SUB — a background thread continuously receives the
    server's PUB stream, drains any queued messages to keep only the latest,
    and stores it in a frame cache. get_frame() reads from that cache; it never
    blocks on the network, so it is safe to call from a GUI thread.

    Control (ping / get_serial / set_intensity): ZMQ REQ/REP on port+1.

    Usage:
        sensor = RemoteDigitSensor(host="192.168.1.10", port=9100)
        sensor.connect()          # starts background SUB thread, waits for first frame
        frame = sensor.get_frame()
        sensor.disconnect()
    """

    def __init__(
        self,
        host: str,
        port: int = _DEFAULT_PORT,
        preprocessing: Optional[PreprocessingInterface] = None,
        first_frame_timeout: float = 5.0,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._host = host
        self._pub_port = port
        self._rep_port = port + 1
        self._first_frame_timeout = first_frame_timeout

        self._ctx = zmq.Context()

        # REQ/REP for control — owned by main thread
        self._req: Optional[zmq.Socket] = None
        self._req_lock = threading.Lock()
        self._serial: Optional[str] = None

        # Frame cache written by SUB thread, read by get_frame()
        self._cached_frame: Optional[np.ndarray] = None
        self._cached_seq: int = -1
        self._cached_ts: float = 0.0        # server wall-clock time (for cross-machine age)
        self._cached_recv_t: float = 0.0    # client monotonic time when frame was stored
        self._frame_lock = threading.Lock()

        self._running = False
        self._sub_thread: Optional[threading.Thread] = None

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

        self._running = True
        self._sub_thread = threading.Thread(target=self._sub_loop, daemon=True, name="digit-sub")
        self._sub_thread.start()

        deadline = time.monotonic() + self._first_frame_timeout
        while True:
            with self._frame_lock:
                if self._cached_frame is not None:
                    break
            if time.monotonic() >= deadline:
                self._running = False
                raise RuntimeError(
                    f"Timed out waiting for first frame from DIGIT ZMQ server at {self._host}"
                )
            time.sleep(0.005)

    def disconnect(self) -> None:
        self._running = False
        if self._sub_thread is not None:
            self._sub_thread.join(timeout=2.0)
            self._sub_thread = None
        if self._req is not None:
            self._req.close(linger=0)
            self._req = None
        self._ctx.term()

    def _get_raw_frame(self) -> np.ndarray:
        with self._frame_lock:
            if self._cached_frame is None:
                raise RuntimeError("No frame available — call connect() first")
            return self._cached_frame.copy()

    def get_frame_with_seq(self) -> tuple:
        """Atomically return (frame_copy, seq, age_ms).

        Prefer this over separate get_frame() + frame_seq calls to avoid the
        race where the SUB thread updates the cache between the two reads.
        age_ms is the wall-clock age of the frame; requires NTP-synced clocks
        for cross-machine accuracy, but is always valid on a single host.
        Negative values indicate the server clock is slightly ahead (clock drift);
        clamp to 0 for display purposes.
        """
        with self._frame_lock:
            if self._cached_frame is None:
                raise RuntimeError("No frame available — call connect() first")
            frame = self._cached_frame.copy()
            seq = self._cached_seq
            server_age_ms = max(0.0, (time.time() - self._cached_ts) * 1000.0)
            cache_age_ms = (time.monotonic() - self._cached_recv_t) * 1000.0
        return frame, seq, server_age_ms, cache_age_ms

    def get_serial(self) -> str:
        return self._serial or ""

    @property
    def frame_seq(self) -> int:
        """Sequence number of the most recently received frame (-1 before first)."""
        return self._cached_seq

    @property
    def frame_age_ms(self) -> float:
        """Wall-clock age of the cached frame in milliseconds (clamped to 0)."""
        return max(0.0, (time.time() - self._cached_ts) * 1000.0)

    # ── background SUB thread ─────────────────────────────────────────────────

    def _sub_loop(self) -> None:
        sub = self._ctx.socket(zmq.SUB)
        # CONFLATE=1: ZMQ's I/O thread continuously drains the TCP receive buffer
        # and keeps only the latest message in a 1-slot mailbox.  recv() always
        # returns the freshest frame, no matter how many built up in TCP.
        # This is safe with RCVTIMEO + direct recv() — the earlier CONFLATE bug
        # was specific to poll() + CONFLATE (poll doesn't signal POLLIN when
        # CONFLATE is set); direct recv() with a timeout has no such issue.
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.RCVBUF, 16384)   # small TCP recv buffer; CONFLATE handles the rest
        sub.setsockopt(zmq.RCVTIMEO, 200)   # unblock every 200 ms to check _running
        sub.setsockopt(zmq.SUBSCRIBE, _TOPIC)
        sub.connect(f"tcp://{self._host}:{self._pub_port}")
        try:
            while self._running:
                try:
                    msg = sub.recv()
                except zmq.error.Again:
                    continue  # 200 ms timeout — server quiet, recheck _running

                # wire format: _TOPIC (5 B) + seq u32 + wall_ts f64 BE (12 B) + jpeg
                if len(msg) < _MSG_MIN + 1:
                    continue
                seq, server_ts = struct.unpack(_HDR_FMT, msg[_TOPIC_LEN: _TOPIC_LEN + _HDR_SIZE])
                buf = np.frombuffer(msg[_TOPIC_LEN + _HDR_SIZE:], dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                recv_t = time.monotonic()
                with self._frame_lock:
                    self._cached_frame = frame
                    self._cached_seq = seq
                    self._cached_ts = server_ts
                    self._cached_recv_t = recv_t
        finally:
            sub.close(linger=0)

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
