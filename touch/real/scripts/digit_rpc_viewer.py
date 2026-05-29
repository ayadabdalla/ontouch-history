#!/usr/bin/env python3
"""
Live viewer for a running DIGIT RPC server.

Usage:
    python digit_rpc_viewer.py --host 127.0.0.1 --port 9100
    python digit_rpc_viewer.py --host 192.168.1.10          # remote server

Press ESC or q to quit.
"""

import argparse

import cv2

from touch.real.digit_rpc_client import RemoteDigitSensor

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9100


def main() -> None:
    p = argparse.ArgumentParser(description="DIGIT RPC live viewer")
    p.add_argument("--host", default=_DEFAULT_HOST)
    p.add_argument("--port", type=int, default=_DEFAULT_PORT)
    p.add_argument("--quality", type=int, default=85, help="JPEG quality 1-100 (default: 85)")
    args = p.parse_args()

    sensor = RemoteDigitSensor(host=args.host, port=args.port, jpeg_quality=args.quality)
    sensor.connect()
    print(f"Connected to DIGIT {sensor.get_serial()} at {args.host}:{args.port}")
    print("Press ESC or q to quit.")

    while True:
        frame = sensor.get_frame()
        if frame is not None:
            cv2.imshow("DIGIT", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
