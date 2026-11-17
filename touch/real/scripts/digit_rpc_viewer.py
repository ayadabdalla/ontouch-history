#!/usr/bin/env python3
"""
Live viewer / liveness probe for a running DIGIT RPC server.

Three ways to watch the stream, in order of preference for your environment:
  * a native window (needs a display — fails inside containers / bare SSH);
  * --save PATH: writes the latest overlaid frame to an image file you open in
    VS Code (its preview auto-refreshes), which works headless in a dev container;
  * a one-line console readout (always available) with delivered-FPS and a Δ
    indicator that spikes when you touch the sensor.

It auto-selects: window if a display is available, else console. --save can be
added to any mode. This avoids the old failure where cv2.imshow silently hung
(or no window opened) on a machine with no display.

Usage:
    python digit_rpc_viewer.py --host <digit-host> --port 9200
    python digit_rpc_viewer.py --host <digit-host> --port 9200 --no-gui
    python digit_rpc_viewer.py --host <digit-host> --port 9200 --save /tmp/digit_live.png

Press ESC or q to quit the window, or Ctrl-C in console mode.
"""

import argparse
import os
import sys
import time
import xmlrpc.client

import cv2
import numpy as np

from touch.real.digit_rpc_client import RemoteDigitSensor

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9100


def _gui_available() -> bool:
    """True only if a window can actually open — otherwise imshow would hang/raise."""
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


def _annotate(frame: np.ndarray, fps: float, delta: float, touch: bool) -> np.ndarray:
    disp = frame.copy()
    label = f"{fps:4.0f} fps  d={delta:5.2f}" + ("  TOUCH" if touch else "")
    cv2.putText(disp, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255) if touch else (0, 255, 0), 2, cv2.LINE_AA)
    return disp


def _atomic_save(path: str, img: np.ndarray) -> None:
    """Write via a temp file + rename so a viewer never reads a half-written image."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)  # encode by the real extension, not the .tmp name
    if not ok:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, path)


class _Meter:
    """Tracks delivered FPS (distinct frames/s) and frame-to-frame Δ on contact.

    FPS is an EMA of inter-frame intervals rather than a fixed-window count, so it
    reflects the true rate within a frame or two instead of reading 0 until the
    first window elapses. It decays to 0 only when frames genuinely stop, making
    a sustained 0 a reliable sign of a real stall — not just meter warmup.
    """

    _STALL_SEC = 0.5  # no new frame for this long ⇒ report 0 (actually stalled)

    def __init__(self) -> None:
        self._last_seq = None
        self._prev: "np.ndarray | None" = None
        self._last_t: "float | None" = None
        self.fps = 0.0
        self.delta = 0.0

    def update(self, frame: np.ndarray, seq: int) -> None:
        now = time.monotonic()
        if seq != self._last_seq:  # a genuinely new frame, not a re-read of the cache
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
            self.fps = 0.0  # frames actually stopped arriving


def _run_gui(sensor, meter, thresh, seconds, save_path) -> None:
    win = "DIGIT"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start = last_save = time.monotonic()
    while True:
        frame = sensor.get_frame()
        if frame is not None:
            meter.update(frame, sensor.frame_seq)
            disp = _annotate(frame, meter.fps, meter.delta, meter.delta > thresh)
            cv2.imshow(win, disp)
            if save_path and time.monotonic() - last_save >= 0.2:
                _atomic_save(save_path, disp); last_save = time.monotonic()
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:  # window closed via [x]
            break
        if seconds is not None and time.monotonic() - t_start >= seconds:
            break
    cv2.destroyAllWindows()


def _run_console(sensor, meter, thresh, seconds, save_path) -> None:
    t_start = time.monotonic()
    last_print = last_save = 0.0
    try:
        while True:
            frame = sensor.get_frame()
            if frame is not None:
                meter.update(frame, sensor.frame_seq)
            now = time.monotonic()
            if save_path and frame is not None and now - last_save >= 0.2:
                _atomic_save(save_path, _annotate(frame, meter.fps, meter.delta,
                                                  meter.delta > thresh))
                last_save = now
            if now - last_print >= 0.5:
                tag = "TOUCH" if meter.delta > thresh else "     "
                sys.stdout.write(f"\r  {meter.fps:5.1f} fps   d={meter.delta:6.2f}   {tag}   ")
                sys.stdout.flush()
                last_print = now
            if seconds is not None and now - t_start >= seconds:
                break
            time.sleep(0.005)  # read the cache at ~200 Hz; no busy-spin
    except KeyboardInterrupt:
        pass
    print()


def _run_gui_mjpeg(cap: cv2.VideoCapture, meter: _Meter, thresh: float,
                   seconds, save_path) -> None:
    """Display loop using a direct MJPEG stream — no XML/base64 overhead."""
    win = "DIGIT"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start = last_save = time.monotonic()
    seq = 0
    prev_fp = None
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        fp = frame[frame.shape[0] // 2].tobytes()  # middle row as change fingerprint
        if fp != prev_fp:
            seq += 1
            prev_fp = fp
        meter.update(frame, seq)
        disp = _annotate(frame, meter.fps, meter.delta, meter.delta > thresh)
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


def _run_console_mjpeg(cap: cv2.VideoCapture, meter: _Meter, thresh: float,
                       seconds, save_path) -> None:
    t_start = time.monotonic()
    last_print = last_save = 0.0
    seq = 0
    prev_fp = None
    try:
        while True:
            ret, frame = cap.read()
            if ret:
                fp = frame[frame.shape[0] // 2].tobytes()
                if fp != prev_fp:
                    seq += 1
                    prev_fp = fp
                meter.update(frame, seq)
            now = time.monotonic()
            if save_path and ret and now - last_save >= 0.2:
                _atomic_save(save_path, _annotate(frame, meter.fps, meter.delta,
                                                  meter.delta > thresh))
                last_save = now
            if now - last_print >= 0.5:
                tag = "TOUCH" if meter.delta > thresh else "     "
                sys.stdout.write(f"\r  {meter.fps:5.1f} fps   d={meter.delta:6.2f}   {tag}   ")
                sys.stdout.flush()
                last_print = now
            if seconds is not None and now - t_start >= seconds:
                break
    except KeyboardInterrupt:
        pass
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="DIGIT RPC live viewer / liveness probe")
    p.add_argument("--host", default=_DEFAULT_HOST)
    p.add_argument("--port", type=int, default=_DEFAULT_PORT)
    p.add_argument("--quality", type=int, default=85, help="JPEG quality 1-100 (default: 85)")
    p.add_argument("--no-gui", action="store_true", help="force the console readout")
    p.add_argument("--save", metavar="PATH", default=None,
                   help="write the live overlaid frame to PATH (open it in VS Code; "
                        "the preview auto-refreshes). Works headless.")
    p.add_argument("--touch-thresh", type=float, default=2.0,
                   help="mean |Δ| above which contact is flagged (default: 2.0)")
    p.add_argument("--seconds", type=float, default=None,
                   help="run for N seconds then exit (default: until quit)")
    p.add_argument("--mjpeg-port", type=int, default=None, metavar="PORT",
                   help="Connect to MJPEG stream on this port instead of XML-RPC frames "
                        "(server must be started with --mjpeg-port). Much faster: no "
                        "XML/base64 overhead, OpenCV decodes JPEG natively in C++.")
    args = p.parse_args()

    if args.mjpeg_port is not None:
        url = f"http://{args.host}:{args.mjpeg_port}/"
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            sys.exit(f"Cannot open MJPEG stream at {url} — "
                     "check that the server was started with --mjpeg-port.")
        serial = "unknown"
        try:
            proxy = xmlrpc.client.ServerProxy(f"http://{args.host}:{args.port}/RPC2")
            serial = proxy.get_serial()
        except Exception:
            pass
        print(f"Connected to DIGIT {serial} — MJPEG at {url}")
        if args.save:
            print(f"Writing live frame to {args.save} — open it in VS Code to watch.")
        meter = _Meter()
        try:
            if not args.no_gui and _gui_available():
                print("Display detected — showing window. Press ESC or q to quit.")
                _run_gui_mjpeg(cap, meter, args.touch_thresh, args.seconds, args.save)
            else:
                why = "forced --no-gui" if args.no_gui else "no display detected"
                print(f"Running headless ({why}) — console readout. Ctrl-C to quit.")
                if not args.save:
                    print("Tip: add --save /tmp/digit_live.png to see the image in VS Code.")
                print("Press/release the sensor: 'd' should rise and TOUCH should flag.")
                _run_console_mjpeg(cap, meter, args.touch_thresh, args.seconds, args.save)
        finally:
            cap.release()
        return

    sensor = RemoteDigitSensor(host=args.host, port=args.port, jpeg_quality=args.quality)
    sensor.connect()
    print(f"Connected to DIGIT {sensor.get_serial()} at {args.host}:{args.port}")
    if args.save:
        print(f"Writing live frame to {args.save} — open it in VS Code to watch.")

    meter = _Meter()
    try:
        if not args.no_gui and _gui_available():
            print("Display detected — showing window. Press ESC or q to quit.")
            _run_gui(sensor, meter, args.touch_thresh, args.seconds, args.save)
        else:
            why = "forced --no-gui" if args.no_gui else "no display detected"
            print(f"Running headless ({why}) — console readout. Ctrl-C to quit.")
            if not args.save:
                print("Tip: add --save /tmp/digit_live.png to see the image in VS Code.")
            print("Press/release the sensor: 'd' should rise and TOUCH should flag.")
            _run_console(sensor, meter, args.touch_thresh, args.seconds, args.save)
    finally:
        sensor.disconnect()


if __name__ == "__main__":
    main()
