#!/usr/bin/env python3
"""
Live viewer for a running DIGIT ZMQ server.

Displays the frame stream in a window (if a display is available), or falls
back to a console readout with delivered-FPS and a touch-delta indicator.
--save PATH writes the latest overlaid frame to a file (open in VS Code;
its preview auto-refreshes), which works headless inside dev containers.
--record DIR saves every unique frame to DIR as numbered JPEGs on exit.

Usage:
    python digit_zmq_viewer.py --host 172.29.5.22 --port 9100
    python digit_zmq_viewer.py --host 172.29.5.22 --port 9100 --no-gui
    python digit_zmq_viewer.py --host 172.29.5.22 --port 9100 --record /tmp/capture
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

from touch.real.digit_zmq_client import RemoteDigitSensor

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9100
_NO_SIGNAL_MS = 1000.0   # cache age above which we declare the server gone


def _gui_available() -> bool:
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        return False
    try:
        cv2.namedWindow("__digit_probe__")
        cv2.destroyWindow("__digit_probe__")
        return True
    except cv2.error:
        return False


def _annotate(frame: np.ndarray, fps: float, delta: float, touch: bool,
              server_age_ms: float = 0.0, cache_age_ms: float = 0.0) -> np.ndarray:
    disp = frame.copy()
    cv2.putText(disp, f"{fps:4.0f} fps  d={delta:5.2f}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    if touch:
        cv2.putText(disp, "TOUCH",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    if cache_age_ms > _NO_SIGNAL_MS:
        cv2.putText(disp, "NO SIGNAL",
                    (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(disp, f"lag={server_age_ms:.0f}ms  recv={cache_age_ms:.0f}ms",
                    (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return disp


def _atomic_save(path: str, img: np.ndarray) -> None:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, path)


class _Meter:
    """EMA-based FPS + frame-to-frame Δ tracker."""

    _STALL_SEC = 0.5

    def __init__(self) -> None:
        self._last_seq = None
        self._prev: "np.ndarray | None" = None
        self._last_t: "float | None" = None
        self.fps = 0.0
        self.delta = 0.0

    def update(self, frame: np.ndarray, seq: int) -> None:
        now = time.monotonic()
        if seq != self._last_seq:
            if self._last_t is not None:
                dt = now - self._last_t
                if dt > 0:
                    inst = 1.0 / dt
                    self.fps = inst if self.fps == 0.0 else 0.8 * self.fps + 0.2 * inst
            self._last_t = now
            self._last_seq = seq
            if self._prev is not None:
                self.delta = float(
                    np.abs(frame.astype(np.int16) - self._prev.astype(np.int16)).mean()
                )
            self._prev = frame
        elif self._last_t is not None and now - self._last_t > self._STALL_SEC:
            self.fps = 0.0


def _run_gui(sensor: RemoteDigitSensor, meter: _Meter,
             thresh: float, seconds, save_path, record_buf) -> None:
    win = "DIGIT"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start = last_save = time.monotonic()
    while True:
        frame, seq, server_age_ms, cache_age_ms = sensor.get_frame_with_seq()
        meter.update(frame, seq)
        if record_buf is not None and seq != getattr(_run_gui, "_last_rec_seq", -1):
            _run_gui._last_rec_seq = seq
            record_buf.append(frame.copy())
        disp = _annotate(frame, meter.fps, meter.delta, meter.delta > thresh,
                         server_age_ms, cache_age_ms)
        cv2.imshow(win, disp)
        if save_path and time.monotonic() - last_save >= 0.2:
            _atomic_save(save_path, disp)
            last_save = time.monotonic()
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if seconds is not None and time.monotonic() - t_start >= seconds:
            break
    cv2.destroyAllWindows()


def _run_console(sensor: RemoteDigitSensor, meter: _Meter,
                 thresh: float, seconds, save_path, record_buf) -> None:
    t_start = time.monotonic()
    last_print = last_save = 0.0
    last_rec_seq = -1
    server_age_ms = cache_age_ms = 0.0
    try:
        while True:
            frame, seq, server_age_ms, cache_age_ms = sensor.get_frame_with_seq()
            meter.update(frame, seq)
            if record_buf is not None and seq != last_rec_seq:
                last_rec_seq = seq
                record_buf.append(frame.copy())
            now = time.monotonic()
            if save_path and now - last_save >= 0.2:
                _atomic_save(save_path, _annotate(frame, meter.fps, meter.delta,
                                                  meter.delta > thresh,
                                                  server_age_ms, cache_age_ms))
                last_save = now
            if now - last_print >= 0.5:
                tag = "TOUCH" if meter.delta > thresh else "     "
                if cache_age_ms > _NO_SIGNAL_MS:
                    age_str = "NO SIGNAL       "
                else:
                    age_str = f"srv={server_age_ms:5.0f}ms  cache={cache_age_ms:5.1f}ms"
                sys.stdout.write(
                    f"\r  {meter.fps:5.1f} fps   d={meter.delta:6.2f}   {age_str}   {tag}   "
                )
                sys.stdout.flush()
                last_print = now
            if seconds is not None and now - t_start >= seconds:
                break
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    print()


def _save_record(record_dir: str, record_buf: deque) -> None:
    if not record_buf:
        print("No frames to save.")
        return
    import datetime
    run_dir = os.path.join(record_dir, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir)
    for i, frame in enumerate(record_buf):
        cv2.imwrite(os.path.join(run_dir, f"{i:06d}.jpg"), frame)
    print(f"Saved {len(record_buf)} frames to {run_dir}/")


def main() -> None:
    p = argparse.ArgumentParser(description="DIGIT ZMQ live viewer")
    p.add_argument("--host", default=_DEFAULT_HOST)
    p.add_argument("--port", type=int, default=_DEFAULT_PORT,
                   help=f"Server PUB port (default: {_DEFAULT_PORT}); REP is port+1")
    p.add_argument("--no-gui", action="store_true")
    p.add_argument("--save", metavar="PATH", default=None,
                   help="Write live frame to PATH (open in VS Code for headless viewing)")
    p.add_argument("--record", metavar="DIR", default=None,
                   help="Save all received frames as numbered JPEGs to DIR on exit")
    p.add_argument("--record-last", type=int, default=600, metavar="N",
                   help="Keep only the last N frames in memory for --record (default: 600 ≈ 10s)")
    p.add_argument("--touch-thresh", type=float, default=2.0,
                   help="Mean |Δ| above which contact is flagged (default: 2.0)")
    p.add_argument("--seconds", type=float, default=None)
    args = p.parse_args()

    record_buf = deque(maxlen=args.record_last) if args.record else None

    sensor = RemoteDigitSensor(host=args.host, port=args.port)
    sensor.connect()
    print(f"Connected to DIGIT {sensor.get_serial()} at {args.host}:{args.port}")
    if args.save:
        print(f"Writing live frame to {args.save} — open in VS Code to watch.")
    if args.record:
        print(f"Recording last {args.record_last} frames — will save to {args.record}/ on exit.")

    meter = _Meter()
    try:
        if not args.no_gui and _gui_available():
            print("Display detected — showing window. Press ESC or q to quit.")
            _run_gui(sensor, meter, args.touch_thresh, args.seconds, args.save, record_buf)
        else:
            why = "--no-gui" if args.no_gui else "no display"
            print(f"Console mode ({why}). Ctrl-C to quit.")
            if not args.save and not args.record:
                print("Tip: add --save /tmp/digit_live.png to see the image in VS Code.")
            _run_console(sensor, meter, args.touch_thresh, args.seconds, args.save, record_buf)
    finally:
        sensor.disconnect()
        if args.record:
            _save_record(args.record, record_buf)


if __name__ == "__main__":
    main()
