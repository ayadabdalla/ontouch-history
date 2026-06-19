#!/usr/bin/env python3
"""
Live frame viewer for a directly-connected DIGIT sensor.

Usage:
    python digit_stream.py --serial D12345
    python digit_stream.py --serial D12345 --intensity-r 10 --intensity-g 10 --intensity-b 10
"""

import argparse
import signal
import sys
from typing import Optional, Tuple

import cv2

from touch.real.digit import DigitSensor


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stream frames from a DIGIT sensor to a display window")
    p.add_argument("--serial", required=True, help="DIGIT serial number (e.g. D12345)")
    p.add_argument("--intensity-r", type=int, metavar="0-15", help="Red LED intensity (0–15)")
    p.add_argument("--intensity-g", type=int, metavar="0-15", help="Green LED intensity (0–15)")
    p.add_argument("--intensity-b", type=int, metavar="0-15", help="Blue LED intensity (0–15)")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    intensity_rgb: Optional[Tuple[int, int, int]] = None
    if any(v is not None for v in (args.intensity_r, args.intensity_g, args.intensity_b)):
        r = args.intensity_r if args.intensity_r is not None else 15
        g = args.intensity_g if args.intensity_g is not None else 15
        b = args.intensity_b if args.intensity_b is not None else 15
        intensity_rgb = (r, g, b)

    sensor = DigitSensor(serial=args.serial, intensity_rgb=intensity_rgb)
    sensor.connect()
    print(f"[digit_stream] Connected to {args.serial}. Press 'q' or Ctrl-C to quit.")

    def _shutdown(_sig, _frame):
        print("\n[digit_stream] Shutting down...")
        sensor.disconnect()
        cv2.destroyAllWindows()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    window = f"DIGIT {args.serial}"
    while True:
        frame = sensor.get_frame()
        if frame is None:
            continue
        cv2.imshow(window, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    sensor.disconnect()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
