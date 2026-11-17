#!/usr/bin/env python3
"""
Live DIGIT view through the D2T dataset viewer's contact filter.

Runs ``touch.preprocessing.optical.ContactContrast`` — signed background
difference, luma, CLAHE, min-max stretch, gamma — on live sensors, so what you
see at the gel matches the "Digit diff" tile in
``visualization/scripts/visualize_depth_to_touch_dataset.py``.

Per sensor the panel shows: current frame | filtered (grey) | filtered (Turbo) |
background reference — the same row visualize_digit_contact_contrast.py draws for
recorded frames, so live and recorded gels look alike.

Usage:
    # local, USB-connected
    python digit_contact_contrast_viewer.py --serial D20955
    python digit_contact_contrast_viewer.py --serial D20955 --serial D20956

    # remote, against digit_zmq_server.py
    python digit_contact_contrast_viewer.py --remote <digit-host>:9100

    # headless (dev container): writes the panel to a file VS Code can preview
    python digit_contact_contrast_viewer.py --serial D20955 --save /tmp/digit.png

Keys: r = recapture background,  q / ESC = quit.
"""

import argparse
import time

import cv2

from touch.preprocessing.optical import ContactContrast
from visualization.contact_contrast_panel import (
    atomic_save,
    contrast_row,
    gui_available,
    stack_rows,
)

_WINDOW = "DIGIT contact contrast"


def _open_sensors(args):
    """Build and connect every requested sensor. Returns [(name, sensor), ...]."""
    sensors = []
    for serial in args.serial or []:
        from touch.real.digit import DigitSensor
        sensors.append((serial, DigitSensor(serial=serial)))
    for endpoint in args.remote or []:
        from touch.real.digit_zmq_client import RemoteDigitSensor
        host, _, port = endpoint.partition(":")
        sensors.append((endpoint, RemoteDigitSensor(host=host, port=int(port or 9100))))
    for name, sensor in sensors:
        print(f"[{name}] connecting…")
        sensor.connect()
    return sensors


def _capture_background(name, sensor, warmup: int, settle: float):
    """Discard the first frames (auto-exposure still settling), then keep one."""
    print(f"[{name}] capturing background — do not touch the gel.")
    for _ in range(warmup):
        if sensor.get_frame() is not None:
            time.sleep(settle)
    frame = sensor.get_frame()
    if frame is None:
        raise RuntimeError(f"[{name}] could not capture a background frame.")
    return frame.copy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serial", action="append", metavar="SERIAL",
                   help="USB-connected DIGIT serial, e.g. D20955 (repeatable)")
    p.add_argument("--remote", action="append", metavar="HOST[:PORT]",
                   help="DIGIT ZMQ server endpoint, default port 9100 (repeatable)")
    p.add_argument("--clahe-clip", type=float, default=24.0,
                   help="CLAHE clip limit; 0 disables CLAHE (default: 24.0)")
    p.add_argument("--clahe-tile", type=int, default=4,
                   help="CLAHE tile grid, N x N (default: 4)")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="Gamma of the final LUT; <1 brightens midtones (default: 0.5)")
    p.add_argument("--no-normalize", action="store_true",
                   help="Skip the min-max stretch before the gamma LUT")
    p.add_argument("--warmup", type=int, default=20,
                   help="Frames discarded before the background is taken (default: 20)")
    p.add_argument("--save", metavar="PATH", default=None,
                   help="Write the panel to PATH ~5x/s (headless viewing)")
    p.add_argument("--seconds", type=float, default=None,
                   help="Exit after this many seconds")
    args = p.parse_args()

    if not (args.serial or args.remote):
        p.error("give at least one --serial or --remote")

    filt = ContactContrast(
        clahe_clip=args.clahe_clip,
        clahe_tile=(args.clahe_tile, args.clahe_tile),
        gamma=args.gamma,
        normalize=not args.no_normalize,
    )

    gui = gui_available()
    if not gui and not args.save:
        p.error("no display available — rerun with --save PATH")

    sensors = _open_sensors(args)
    backgrounds = {}
    try:
        for name, sensor in sensors:
            backgrounds[name] = _capture_background(name, sensor, args.warmup, 0.05)
        print("Background captured. Press 'r' to recapture, 'q' to quit.")

        if gui:
            cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
        t_start = last_save = time.monotonic()
        while True:
            rows = []
            for name, sensor in sensors:
                frame = sensor.get_frame()
                if frame is None:
                    continue
                rows.append(contrast_row(name, frame, backgrounds[name], filt))
            panel = stack_rows(rows)
            if panel is not None:
                if gui:
                    cv2.imshow(_WINDOW, panel)
                now = time.monotonic()
                if args.save and now - last_save >= 0.2:
                    atomic_save(args.save, panel)
                    last_save = now

            key = (cv2.waitKey(1) & 0xFF) if gui else 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                for name, sensor in sensors:
                    backgrounds[name] = _capture_background(name, sensor, args.warmup, 0.05)
                print("Background recaptured.")
            if gui and cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if not gui:
                time.sleep(0.005)
            if args.seconds is not None and time.monotonic() - t_start >= args.seconds:
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        for name, sensor in sensors:
            sensor.disconnect()
        cv2.destroyAllWindows()
        print("Sensors disconnected.")


if __name__ == "__main__":
    main()
