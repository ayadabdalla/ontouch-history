from __future__ import annotations

import threading
import time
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

    By default a background thread continuously prefetches the latest frame and
    caches it locally, so get_frame() returns immediately without paying a
    network round trip on the caller's hot path — the consumer's loop rate is
    decoupled from the link RTT. Set prefetch=False to fetch synchronously on
    every get_frame() instead (one round trip per call).

    Usage:
        sensor = RemoteDigitSensor(host="<digit-host>", port=9100)
        sensor.connect()
        frame = sensor.get_frame()   # np.ndarray same as local DigitSensor
    """

    def __init__(
        self,
        host: str,
        port: int = _DEFAULT_PORT,
        preprocessing: Optional[PreprocessingInterface] = None,
        jpeg_quality: int = 85,
        prefetch: bool = True,
        prefetch_fps: float = 90.0,   # only used in the polling fallback; kept just
                                      # above the ~60 fps capture rate so it catches
                                      # every frame without starving the capture loop
        first_frame_timeout: float = 5.0,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._url = f"http://{host}:{port}/RPC2"
        self._proxy = xmlrpc.client.ServerProxy(self._url, allow_none=True)
        self._serial: Optional[str] = None
        self._jpeg_quality = jpeg_quality

        self._prefetch = prefetch
        self._prefetch_fps = prefetch_fps
        self._first_frame_timeout = first_frame_timeout
        self._frame_lock = threading.Lock()
        self._cached: Optional[np.ndarray] = None
        self._cached_seq: int = -1
        self._running = False
        self._stream_thread: Optional[threading.Thread] = None

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        """Lightweight handshake — confirms the server is reachable and caches the serial.

        The server connects to the physical sensor at startup; this method does
        NOT trigger a server-side reconnect (which would cause a USB reconnect
        cycle on an already-streaming sensor). When prefetch is enabled it also
        starts the background frame-prefetch thread.
        """
        if not self.ping():
            raise RuntimeError(
                f"Cannot reach DIGIT RPC server at {self._url} — "
                "check that digit_rpc_server.py is running."
            )
        self._serial = self._proxy.get_serial()
        if self._prefetch:
            self._start_prefetch()

    def disconnect(self) -> None:
        self._stop_prefetch()

    def _get_raw_frame(self) -> np.ndarray:
        if self._prefetch:
            frame = self._read_cached(block_for_first=True)
            if frame is not None:
                return frame
            # Prefetch thread not producing yet — fall through to a sync fetch.
        return self._fetch_sync()

    def get_serial(self) -> str:
        if self._serial is None:
            self._serial = self._proxy.get_serial()
        return self._serial

    @property
    def frame_seq(self) -> int:
        """Sequence number of the most recently cached frame — advances once per
        delivered frame. -1 before the first frame, or when prefetch is disabled.
        Lets a consumer detect a genuinely new frame without diffing pixels."""
        return self._cached_seq

    # ── prefetch ──────────────────────────────────────────────────────────────

    def _start_prefetch(self) -> None:
        if self._running:
            return
        self._running = True
        self._stream_thread = threading.Thread(
            target=self._prefetch_loop, name="digit-prefetch", daemon=True
        )
        self._stream_thread.start()

    def _stop_prefetch(self) -> None:
        self._running = False
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=2.0)
            self._stream_thread = None

    def _prefetch_loop(self) -> None:
        # The prefetch thread owns its own ServerProxy: an xmlrpc connection is
        # not safe to share with the control-path proxy across threads.
        proxy = xmlrpc.client.ServerProxy(self._url, allow_none=True)
        period = 1.0 / self._prefetch_fps if self._prefetch_fps > 0 else 0.0
        use_longpoll = True   # server blocks until a new frame: 1 request per frame
        last_seq = -1
        while self._running:
            t0 = time.monotonic()
            try:
                if use_longpoll:
                    try:
                        result = proxy.get_frame_jpeg_after(last_seq, 1000)
                    except xmlrpc.client.Fault:
                        # Server predates long-poll — fall back to paced polling.
                        use_longpoll = False
                        continue
                else:
                    result = proxy.get_frame_jpeg(self._jpeg_quality)
                if isinstance(result, dict) and "error" not in result:
                    new_seq = self._cache_decoded(result)
                    if new_seq is not None:
                        last_seq = new_seq
            except Exception:
                # Transient network/server hiccup — keep the last good frame and retry.
                time.sleep(0.05)
            # Long-poll blocks server-side, so it self-paces; only the polling
            # fallback needs client-side rate limiting.
            if not use_longpoll and period:
                dt = time.monotonic() - t0
                if dt < period:
                    time.sleep(period - dt)

    def _cache_decoded(self, result: dict) -> Optional[int]:
        """Decode the JPEG payload into the frame cache; returns its seq.

        Skips the decode when the seq is unchanged (e.g. a long-poll that timed
        out without a new frame), so a stalled stream costs nothing.
        """
        seq = result.get("seq")
        if seq is not None and seq == self._cached_seq:
            return seq
        buf = np.frombuffer(result["data"].data, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        with self._frame_lock:
            self._cached = frame
            self._cached_seq = seq if seq is not None else self._cached_seq + 1
            return self._cached_seq

    def _read_cached(self, block_for_first: bool) -> Optional[np.ndarray]:
        deadline = time.monotonic() + self._first_frame_timeout
        while True:
            with self._frame_lock:
                if self._cached is not None:
                    return self._cached.copy()
            if not block_for_first or time.monotonic() >= deadline:
                return None
            time.sleep(0.002)

    def _fetch_sync(self) -> np.ndarray:
        result = self._proxy.get_frame_jpeg(self._jpeg_quality)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"Remote get_frame failed: {result['error']}")
        buf = np.frombuffer(result["data"].data, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # ── extras ───────────────────────────────────────────────────────────────

    def ping(self) -> bool:
        """Return True if the server is reachable."""
        try:
            return bool(self._proxy.ping())
        except Exception:
            return False
