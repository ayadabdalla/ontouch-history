#!/usr/bin/env python3
"""
DIGIT tactile sensor ZMQ server.

Runs on the machine physically connected to the DIGIT sensor. Publishes
JPEG frames over a ZMQ PUB socket and handles control requests over a ZMQ
REP socket.

Frame message (PUB):
    b"digit" + struct.pack("!Id", seq, wall_time) + jpeg_bytes

Control protocol (REP, JSON):
    {"cmd": "ping"}                              → {"ok": true}
    {"cmd": "get_serial"}                        → {"serial": "D12345"}
    {"cmd": "set_intensity", "r":, "g":, "b":}  → {"ok": true} | {"error": "..."}

Frames are published only over PUB — there is no get_frame REP command.

Usage:
    python digit_zmq_server.py --serial D12345
    python digit_zmq_server.py --serial D12345 --host 0.0.0.0 --port 9100
"""

import argparse
import struct
import threading
import time
import traceback

import cv2
import zmq

from touch.real.digit import DigitSensor

_DEFAULT_HOST = "0.0.0.0"
_DEFAULT_PORT = 9100
_DEFAULT_JPEG_QUALITY = 85
_TOPIC = b"digit"
# wire format: _TOPIC (5 B) + struct.pack("!Id", seq, wall_time) (12 B) + jpeg
_HDR_FMT = "!Id"


class DigitZMQServer:
    """Streams DIGIT frames over ZMQ PUB; handles control via ZMQ REP.

    pub_port (--port):        frame stream
    rep_port (--port + 1):   control interface
    """

    def __init__(self, serial: str, host: str = _DEFAULT_HOST,
                 pub_port: int = _DEFAULT_PORT,
                 intensity_rgb=None,
                 jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
                 fps=None) -> None:
        self._sensor = DigitSensor(serial=serial, intensity_rgb=intensity_rgb, fps=fps)
        self._jpeg_quality = jpeg_quality
        self._host = host
        self._pub_port = pub_port
        self._rep_port = pub_port + 1

        self._ctx = zmq.Context()

        # REP socket lives in the main thread (control loop)
        self._rep = self._ctx.socket(zmq.REP)
        self._rep.bind(f"tcp://{host}:{self._rep_port}")

        # PUB socket is created inside _stream_loop — ZMQ sockets must only
        # be used from the thread that created them
        self._running = False
        self._seq = 0

        # Capture cache: _capture_loop writes here; _stream_loop reads.
        # Separating the two threads means the publish thread always picks up
        # the latest V4L2 frame rather than one that buffered while encoding.
        self._cap_frame = None
        self._cap_ts: float = 0.0   # wall-clock at capture time (used as wire timestamp)
        self._cap_seq: int = 0
        self._cap_cond = threading.Condition()

        print(f"[DigitZMQServer] pub=tcp://{host}:{pub_port}  rep=tcp://{host}:{self._rep_port}")

    def start(self) -> None:
        self._sensor.connect()
        print(f"[DigitZMQServer] serial={self._sensor.get_serial()}  quality={self._jpeg_quality}")

        self._running = True
        capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="digit-cap")
        stream_thread  = threading.Thread(target=self._stream_loop,  daemon=True, name="digit-pub")
        capture_thread.start()
        stream_thread.start()

        print("[DigitZMQServer] Serving — Ctrl-C to stop")
        try:
            self._control_loop()
        except KeyboardInterrupt:
            print("\n[DigitZMQServer] Shutting down...")
        finally:
            self._running = False
            with self._cap_cond:
                self._cap_cond.notify_all()   # unblock stream thread's wait_for
            capture_thread.join(timeout=2.0)
            stream_thread.join(timeout=2.0)
            self._sensor.disconnect()
            self._rep.close(linger=0)
            self._ctx.term()
            print("[DigitZMQServer] Done.")

    # ── capture thread ────────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """Drain V4L2 at full camera rate; always keep the latest raw frame.

        Separating capture from encode+publish means the publish thread
        never reads a buffered-while-encoding stale frame — it always picks
        up whichever frame was most recently captured when it became free.
        """
        while self._running:
            try:
                frame = self._sensor.get_frame()
            except Exception:
                traceback.print_exc()
                continue
            if frame is None:
                continue
            ts = time.time()   # stamp as close to capture return as possible
            with self._cap_cond:
                self._cap_frame = frame
                self._cap_ts = ts
                self._cap_seq += 1
                self._cap_cond.notify()

    # ── publish thread ────────────────────────────────────────────────────────

    def _stream_loop(self) -> None:
        # Create and own the PUB socket here — ZMQ sockets belong to the
        # thread that created them; crossing threads silently breaks sending.
        pub = self._ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.SNDHWM, 1)      # hard cap: ZMQ internal send queue ≤ 1 frame
        pub.setsockopt(zmq.CONFLATE, 1)    # if supported: replace queued frame with latest
        pub.setsockopt(zmq.SNDBUF, 16384)  # cap OS TCP send buffer
        pub.bind(f"tcp://{self._host}:{self._pub_port}")
        last_seq = 0
        try:
            while self._running:
                with self._cap_cond:
                    # Block until capture thread delivers a frame we haven't published yet
                    self._cap_cond.wait_for(
                        lambda: self._cap_seq != last_seq or not self._running,
                        timeout=0.5,
                    )
                    if not self._running:
                        break
                    frame = self._cap_frame
                    ts    = self._cap_ts
                    last_seq = self._cap_seq
                if frame is None:
                    continue
                try:
                    ok, buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
                    )
                    if not ok:
                        continue
                    jpeg_bytes = buf.tobytes()
                    self._seq += 1
                    pub.send(_TOPIC + struct.pack(_HDR_FMT, self._seq, ts) + jpeg_bytes)
                except zmq.ZMQError:
                    break
                except Exception:
                    traceback.print_exc()
        finally:
            pub.close(linger=0)

    # ── control loop (owns self._rep, main thread) ────────────────────────────

    def _control_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._rep, zmq.POLLIN)
        while self._running:
            if not dict(poller.poll(timeout=200)):
                continue
            try:
                msg = self._rep.recv_json()
            except Exception:
                continue
            cmd = msg.get("cmd", "")
            if cmd == "ping":
                self._rep.send_json({"ok": True})
            elif cmd == "get_serial":
                self._rep.send_json({"serial": self._sensor.get_serial()})
            elif cmd == "set_intensity":
                try:
                    self._sensor.set_intensity_rgb(msg["r"], msg["g"], msg["b"])
                    self._rep.send_json({"ok": True})
                except Exception as e:
                    self._rep.send_json({"error": str(e)})
            else:
                self._rep.send_json({"error": f"unknown cmd: {cmd!r}"})


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DIGIT tactile sensor ZMQ server")
    p.add_argument("--serial", required=True, help="DIGIT serial number (e.g. D12345)")
    p.add_argument("--host", default=_DEFAULT_HOST)
    p.add_argument("--port", type=int, default=_DEFAULT_PORT,
                   help=f"PUB port (default: {_DEFAULT_PORT}); REP uses port+1")
    p.add_argument("--intensity-r", type=int, metavar="0-15")
    p.add_argument("--intensity-g", type=int, metavar="0-15")
    p.add_argument("--intensity-b", type=int, metavar="0-15")
    p.add_argument("--jpeg-quality", type=int, default=_DEFAULT_JPEG_QUALITY, metavar="1-100")
    p.add_argument("--fps", type=int, choices=[30, 60],
                   help="Stream frame rate (QVGA supports 60 and 30; default 60)")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    intensity_rgb = None
    if any(v is not None for v in (args.intensity_r, args.intensity_g, args.intensity_b)):
        r = args.intensity_r if args.intensity_r is not None else 15
        g = args.intensity_g if args.intensity_g is not None else 15
        b = args.intensity_b if args.intensity_b is not None else 15
        intensity_rgb = (r, g, b)
    server = DigitZMQServer(
        serial=args.serial,
        host=args.host,
        pub_port=args.port,
        intensity_rgb=intensity_rgb,
        jpeg_quality=args.jpeg_quality,
        fps=args.fps,
    )
    server.start()


if __name__ == "__main__":
    main()
