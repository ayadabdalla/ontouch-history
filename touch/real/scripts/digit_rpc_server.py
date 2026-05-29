#!/usr/bin/env python3
"""
DIGIT tactile sensor RPC server.

Runs on the machine physically connected to the DIGIT sensor. Streams frames
in a background thread and exposes them over XML-RPC so remote clients can
call get_frame() without holding the USB connection themselves.

Usage:
    python digit_rpc_server.py --serial D12345 --port 9100
    python digit_rpc_server.py --serial D12345 --host 0.0.0.0 --port 9100
"""

import argparse
import signal
import sys
import threading
import time
import traceback
import xmlrpc.client
import xmlrpc.server
from typing import Optional

import cv2
import numpy as np

from touch.real.digit import DigitSensor

_DEFAULT_HOST = "0.0.0.0"
_DEFAULT_PORT = 9100
_STREAM_INTERVAL = 1 / 60  # target ~60 fps capture


class _DigitRPCHandler:
    """XML-RPC callable surface. Holds sensor + streaming state."""

    def __init__(self, serial: str, name: Optional[str] = None, intensity_rgb=None) -> None:
        self._sensor = DigitSensor(serial=serial, name=name, intensity_rgb=intensity_rgb)
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._streaming = False
        self._thread: Optional[threading.Thread] = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def connect(self) -> dict:
        try:
            self._sensor.connect()
            self._start_stream()
            return {"status": "ok", "serial": self._sensor.get_serial()}
        except Exception as e:
            traceback.print_exc()
            return {"error": str(e)}

    def disconnect(self) -> dict:
        self._stop_stream()
        try:
            self._sensor.disconnect()
        except Exception as e:
            return {"error": str(e)}
        return {"status": "ok"}

    def ping(self) -> bool:
        return True

    def get_serial(self) -> str:
        return self._sensor.get_serial()

    # ── frame access ─────────────────────────────────────────────────────────

    def get_frame(self) -> dict:
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return {"error": "no frame yet — sensor may still be initializing"}
        return {
            "data": xmlrpc.client.Binary(frame.tobytes()),
            "shape": list(frame.shape),
            "dtype": str(frame.dtype),
        }

    def get_frame_jpeg(self, quality: int = 85) -> dict:
        """Return the latest frame as JPEG bytes — much smaller than raw."""
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return {"error": "no frame yet — sensor may still be initializing"}
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return {"error": "JPEG encoding failed"}
        return {"data": xmlrpc.client.Binary(buf.tobytes())}

    def set_intensity_rgb(self, r: int, g: int, b: int) -> dict:
        try:
            self._sensor.set_intensity_rgb(r, g, b)
            return {"status": "ok", "r": r, "g": g, "b": b}
        except Exception as e:
            return {"error": str(e)}

    def get_frame_meta(self) -> dict:
        """Return shape and dtype without the pixel data (for client setup)."""
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return {"error": "no frame yet"}
        return {"shape": list(frame.shape), "dtype": str(frame.dtype)}

    # ── internal streaming ────────────────────────────────────────────────────

    def _start_stream(self) -> None:
        if self._streaming:
            return
        self._streaming = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()

    def _stop_stream(self) -> None:
        self._streaming = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _stream_loop(self) -> None:
        while self._streaming:
            try:
                frame = self._sensor.get_frame()
                if frame is not None:
                    with self._lock:
                        self._latest_frame = frame
            except Exception:
                traceback.print_exc()
            time.sleep(_STREAM_INTERVAL)


class DigitRPCServer:
    class _RequestHandler(xmlrpc.server.SimpleXMLRPCRequestHandler):
        rpc_paths = ("/RPC2",)

    def __init__(self, serial: str, host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT, intensity_rgb=None) -> None:
        self._handler = _DigitRPCHandler(serial=serial, intensity_rgb=intensity_rgb)
        self._server = xmlrpc.server.SimpleXMLRPCServer(
            (host, port),
            requestHandler=self._RequestHandler,
            allow_none=True,
            logRequests=True,
        )
        self._server.allow_reuse_address = True

        for method in ("connect", "disconnect", "ping", "get_serial", "get_frame", "get_frame_jpeg", "get_frame_meta", "set_intensity_rgb"):
            self._server.register_function(getattr(self._handler, method), method)

        print(f"[DigitRPCServer] Initialized for serial={serial} on {host}:{port}")

        result = self._handler.connect()
        if "error" in result:
            print(f"[DigitRPCServer] Warning: initial connect failed: {result['error']}")
        else:
            print(f"[DigitRPCServer] Sensor connected and streaming.")

    def start(self) -> None:
        print("[DigitRPCServer] Serving... (Ctrl-C to stop)")
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            print("\n[DigitRPCServer] Shutting down...")
        finally:
            self._handler.disconnect()
            self._server.server_close()
            print("[DigitRPCServer] Done.")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DIGIT tactile sensor RPC server")
    p.add_argument("--serial", required=True, help="DIGIT serial number (e.g. D12345)")
    p.add_argument("--host", default=_DEFAULT_HOST, help=f"Bind host (default: {_DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=_DEFAULT_PORT, help=f"Bind port (default: {_DEFAULT_PORT})")
    p.add_argument("--intensity-r", type=int, metavar="0-15", help="Red LED intensity (0–15)")
    p.add_argument("--intensity-g", type=int, metavar="0-15", help="Green LED intensity (0–15)")
    p.add_argument("--intensity-b", type=int, metavar="0-15", help="Blue LED intensity (0–15)")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    intensity_rgb = None
    if any(v is not None for v in (args.intensity_r, args.intensity_g, args.intensity_b)):
        r = args.intensity_r if args.intensity_r is not None else 15
        g = args.intensity_g if args.intensity_g is not None else 15
        b = args.intensity_b if args.intensity_b is not None else 15
        intensity_rgb = (r, g, b)
    server = DigitRPCServer(serial=args.serial, host=args.host, port=args.port, intensity_rgb=intensity_rgb)

    def _shutdown(sig, frame):
        print(f"\n[DigitRPCServer] Signal {sig} received, shutting down...")
        server._handler.disconnect()
        server._server.server_close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    server.start()


if __name__ == "__main__":
    main()
