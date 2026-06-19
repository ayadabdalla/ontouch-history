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
import functools
import http.server as _http_server
import signal
import socket
import socketserver
import sys
import threading
import traceback
import xmlrpc.client
import xmlrpc.server
from typing import Optional

import cv2
import numpy as np

from touch.real.digit import DigitSensor

_DEFAULT_HOST = "0.0.0.0"
_DEFAULT_PORT = 9100
_DEFAULT_JPEG_QUALITY = 85


class _DigitRPCHandler:
    """XML-RPC callable surface. Holds sensor + streaming state."""

    def __init__(self, serial: str, name: Optional[str] = None, intensity_rgb=None,
                 jpeg_quality: int = _DEFAULT_JPEG_QUALITY) -> None:
        self._sensor = DigitSensor(serial=serial, name=name, intensity_rgb=intensity_rgb)
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None   # encoded once per captured frame
        self._jpeg_quality = int(jpeg_quality)
        self._seq = 0                                # increments on every new frame
        self._cond = threading.Condition()           # guards state + signals new frames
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
        with self._cond:
            frame = self._latest_frame
            seq = self._seq
        if frame is None:
            return {"error": "no frame yet — sensor may still be initializing"}
        return {
            "data": xmlrpc.client.Binary(frame.tobytes()),
            "shape": list(frame.shape),
            "dtype": str(frame.dtype),
            "seq": seq,
        }

    def get_frame_jpeg(self, quality: Optional[int] = None) -> dict:
        """Return the latest frame as JPEG bytes — much smaller than raw.

        The stream loop encodes each captured frame once at the server's
        configured quality, so the common case returns a cached buffer with no
        per-request encode. A caller requesting a different quality triggers a
        one-off re-encode from the cached raw frame.
        """
        with self._cond:
            seq = self._seq
            if quality is None or int(quality) == self._jpeg_quality:
                jpeg = self._latest_jpeg
                frame = None if jpeg is not None else self._latest_frame
            else:
                jpeg = None
                frame = self._latest_frame
        if jpeg is None and frame is None:
            return {"error": "no frame yet — sensor may still be initializing"}
        if jpeg is None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            if not ok:
                return {"error": "JPEG encoding failed"}
            jpeg = buf.tobytes()
        return {"data": xmlrpc.client.Binary(jpeg), "seq": seq}

    def get_frame_jpeg_after(self, last_seq: int = -1, timeout_ms: int = 1000) -> dict:
        """Block until a frame newer than last_seq exists, then return it (JPEG).

        Lets a streaming client issue exactly one request per delivered frame
        instead of polling — no redundant fetches starving the capture loop, so
        the client receives the full capture rate at minimum request load. On
        timeout, returns the current frame (its seq may still equal last_seq).
        """
        with self._cond:
            self._cond.wait_for(
                lambda: self._seq > last_seq, timeout=max(0.0, timeout_ms / 1000.0)
            )
            seq = self._seq
            jpeg = self._latest_jpeg
            frame = None if jpeg is not None else self._latest_frame
        if jpeg is None and frame is None:
            return {"error": "no frame yet — sensor may still be initializing"}
        if jpeg is None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
            if not ok:
                return {"error": "JPEG encoding failed"}
            jpeg = buf.tobytes()
        return {"data": xmlrpc.client.Binary(jpeg), "seq": seq}

    def set_intensity_rgb(self, r: int, g: int, b: int) -> dict:
        try:
            self._sensor.set_intensity_rgb(r, g, b)
            return {"status": "ok", "r": r, "g": g, "b": b}
        except Exception as e:
            return {"error": str(e)}

    def get_frame_meta(self) -> dict:
        """Return shape and dtype without the pixel data (for client setup)."""
        with self._cond:
            frame = self._latest_frame
        if frame is None:
            return {"error": "no frame yet"}
        return {"shape": list(frame.shape), "dtype": str(frame.dtype)}

    def get_seq(self) -> int:
        """Latest frame sequence number (0 until the first frame arrives)."""
        with self._cond:
            return self._seq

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
                    ok, buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
                    )
                    jpeg = buf.tobytes() if ok else None
                    with self._cond:
                        self._latest_frame = frame
                        self._latest_jpeg = jpeg
                        self._seq += 1
                        self._cond.notify_all()   # wake any blocked long-poll waiters
            except Exception:
                traceback.print_exc()


class _MJPEGHandler(_http_server.BaseHTTPRequestHandler):
    """Pushes MJPEG (multipart/x-mixed-replace) from the DIGIT capture loop.

    Each connection runs in its own thread (ThreadingHTTPServer). The handler
    waits on the shared Condition so it fires exactly once per new frame and
    naturally skips intermediate frames when the client is slow — always the
    freshest frame, never a backlog.
    """

    def __init__(self, digit_handler: "_DigitRPCHandler", request, client_address, server):
        self._dh = digit_handler
        super().__init__(request, client_address, server)

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        last_seq = -1
        dh = self._dh
        while True:
            with dh._cond:
                dh._cond.wait_for(lambda: dh._seq > last_seq, timeout=1.0)
                seq = dh._seq
                jpeg = dh._latest_jpeg  # grab reference under lock; bytes is immutable
            if jpeg is None or seq == last_seq:
                continue
            last_seq = seq
            try:
                chunk = (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break

    def log_message(self, *args) -> None:
        pass


class _MJPEGServer:
    """Thin wrapper around ThreadingHTTPServer for the MJPEG stream."""

    def __init__(self, digit_handler: "_DigitRPCHandler", host: str, port: int) -> None:
        handler_cls = functools.partial(_MJPEGHandler, digit_handler)
        self._server = _http_server.ThreadingHTTPServer((host, port), handler_cls)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="mjpeg-server", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()


class _ThreadingXMLRPCServer(socketserver.ThreadingMixIn, xmlrpc.server.SimpleXMLRPCServer):
    """One thread per connection so a slow request can't block the others, and
    so the streaming loop and client polling never serialize behind each other.
    Disables Nagle on each accepted socket — with keep-alive, small request +
    larger response patterns otherwise hit delayed-ACK stalls."""

    daemon_threads = True
    # Don't join per-connection threads on shutdown: with keep-alive they block
    # reading the next request until the client closes. They're daemons anyway.
    block_on_close = False

    def get_request(self):
        sock, addr = super().get_request()
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return sock, addr


class DigitRPCServer:
    class _RequestHandler(xmlrpc.server.SimpleXMLRPCRequestHandler):
        rpc_paths = ("/RPC2",)
        # HTTP/1.1 keeps the TCP connection open across calls. Without this the
        # default HTTP/1.0 closes after every reply, so each frame pays a fresh
        # TCP handshake (and, behind socat ...,fork, a freshly forked process).
        protocol_version = "HTTP/1.1"

    def __init__(self, serial: str, host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT,
                 intensity_rgb=None, jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
                 mjpeg_port: Optional[int] = None) -> None:
        self._handler = _DigitRPCHandler(serial=serial, intensity_rgb=intensity_rgb, jpeg_quality=jpeg_quality)
        self._server = _ThreadingXMLRPCServer(
            (host, port),
            requestHandler=self._RequestHandler,
            allow_none=True,
            logRequests=False,  # per-frame stderr logging is pure overhead online
        )
        self._server.allow_reuse_address = True

        for method in ("connect", "ping", "get_serial", "get_frame", "get_frame_jpeg", "get_frame_jpeg_after", "get_frame_meta", "get_seq", "set_intensity_rgb"):
            self._server.register_function(getattr(self._handler, method), method)

        self._mjpeg: Optional[_MJPEGServer] = None
        if mjpeg_port is not None:
            self._mjpeg = _MJPEGServer(self._handler, host, mjpeg_port)

        print(f"[DigitRPCServer] Initialized for serial={serial} on {host}:{port}")
        if self._mjpeg:
            print(f"[DigitRPCServer] MJPEG stream: http://{host if host != '0.0.0.0' else '<host>'}:{mjpeg_port}/")

        result = self._handler.connect()
        if "error" in result:
            print(f"[DigitRPCServer] Warning: initial connect failed: {result['error']}")
        else:
            print(f"[DigitRPCServer] Sensor connected and streaming.")

    def start(self) -> None:
        if self._mjpeg:
            self._mjpeg.start()
        print("[DigitRPCServer] Serving... (Ctrl-C to stop)")
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            print("\n[DigitRPCServer] Shutting down...")
        finally:
            if self._mjpeg:
                self._mjpeg.stop()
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
    p.add_argument("--jpeg-quality", type=int, default=_DEFAULT_JPEG_QUALITY, metavar="1-100",
                   help=f"Server-side JPEG quality for streamed frames (default: {_DEFAULT_JPEG_QUALITY})")
    p.add_argument("--mjpeg-port", type=int, default=None, metavar="PORT",
                   help="Also serve a raw MJPEG stream on this port (e.g. 9101). "
                        "Viewers can use cv2.VideoCapture to get full-rate frames with "
                        "no XML/base64 overhead.")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    intensity_rgb = None
    if any(v is not None for v in (args.intensity_r, args.intensity_g, args.intensity_b)):
        r = args.intensity_r if args.intensity_r is not None else 15
        g = args.intensity_g if args.intensity_g is not None else 15
        b = args.intensity_b if args.intensity_b is not None else 15
        intensity_rgb = (r, g, b)
    server = DigitRPCServer(serial=args.serial, host=args.host, port=args.port,
                            intensity_rgb=intensity_rgb, jpeg_quality=args.jpeg_quality,
                            mjpeg_port=args.mjpeg_port)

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
