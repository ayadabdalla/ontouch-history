#!/usr/bin/env python3
"""Record raw DIGIT frames straight to disk with no GUI.

Isolation test for the frame-corruption problem: this script never touches
cv2.imshow/waitKey — it only drains DigitSensor.get_frame() and writes lossless
PNGs. If the frames saved here are clean while the live viewers show rolling or
corrupted images, the corruption comes from the display loop; if they are
corrupted here too, it is in the acquisition path.

With --sparsh, each recorded frame additionally runs the same per-frame Sparsh
work as stream_normal_force.py (input building + normal-force predict) while
still saving the raw frames — isolates whether the model load, rather than the
GUI, causes the corruption.

With --zmq, frames come from running digit_zmq_server.py processes instead of
owning the USB devices — capture then lives in dedicated server processes,
isolated from whatever load this process generates. Start one server per
sensor first (REP uses port+1, so space ports by 2):

    python touch/real/scripts/digit_zmq_server.py --serial D20866 --port 9100
    python touch/real/scripts/digit_zmq_server.py --serial D20955 --port 9102

Usage:
    python record_digit_frames.py --serial D20866
    python record_digit_frames.py --serial D20866 D20955 --num-frames 600
    python record_digit_frames.py --serial D20866 --intensity-r 10 --out /tmp/digit_check
    python record_digit_frames.py --serial D20866 D20955 --sparsh
    python record_digit_frames.py --zmq localhost:9100 localhost:9102 --sparsh
"""

import argparse
import hashlib
import os
import time
from datetime import datetime
from pathlib import Path

import cv2

from touch.real.digit import DigitSensor

SPARSH_CKPT_DIR = Path("/models/sparsh/checkpoints")


def main():
    p = argparse.ArgumentParser(description="Record raw DIGIT frames to disk (no GUI)")
    p.add_argument("--serial", nargs="+", metavar="SERIAL",
                   help="Sensor serial(s), e.g. D20866 or D20866 D20955 (direct USB capture)")
    p.add_argument("--zmq", nargs="+", metavar="HOST:PORT",
                   help="Read frames from digit_zmq_server.py endpoint(s) instead of USB, "
                        "e.g. localhost:9100 localhost:9102 (mutually exclusive with --serial)")
    p.add_argument("--num-frames", type=int, default=600,
                   help="Number of distinct frames to record per sensor (default: 600)")
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory (default: recordings/digit_frames_<timestamp>)")
    p.add_argument("--intensity-r", type=int, nargs="+", metavar="0-15",
                   help="LED red intensity per sensor, in --serial order; a single value applies "
                        "to all sensors (green/blue stay at 15)")
    p.add_argument("--sparsh", nargs="?", const="full", choices=["full", "build", "predict"],
                   help="Run Sparsh work per frame, still no GUI. 'full' (default when flag "
                        "given): input building + predict, same load as stream_normal_force.py; "
                        "'build': input building only, no model; 'predict': predict on a dummy "
                        "tensor only, no input building")
    p.add_argument("--ckpt-dir", type=Path, default=SPARSH_CKPT_DIR,
                   help=f"Dir with *.pth task checkpoint and dino_vitbase.ckpt "
                        f"(default: {SPARSH_CKPT_DIR}, only used with --sparsh)")
    p.add_argument("--capture-cpu", type=int, metavar="CORE",
                   help="Reserve this CPU core for the sensor capture threads: the rest of the "
                        "process moves to the other cores and capture pins itself there — "
                        "prevents frame corruption under CPU load (only with --serial)")
    p.add_argument("--fps", type=int, choices=[30, 60],
                   help="Stream frame rate (QVGA supports 60 and 30; default 60). Lower fps "
                        "halves the USB traffic — fewer packet drops under load "
                        "(only with --serial)")
    p.add_argument("--stock", action="store_true",
                   help="Capture with the stock digit_interface.Digit class: blocking "
                        "get_frame() in the main loop, no background capture thread — "
                        "reproduces the Sparsh force-field demo's capture path "
                        "(only with --serial)")
    args = p.parse_args()

    if bool(args.serial) == bool(args.zmq):
        p.error("give exactly one of --serial (USB capture) or --zmq (server capture)")
    if args.capture_cpu is not None and args.zmq:
        p.error("--capture-cpu only applies to direct USB capture (--serial)")
    if args.fps is not None and args.zmq:
        p.error("--fps only applies to direct USB capture (--serial); set it on the server")
    if args.stock and args.zmq:
        p.error("--stock only applies to direct USB capture (--serial)")
    if args.stock and args.capture_cpu is not None:
        p.error("--stock has no capture thread to pin — drop --capture-cpu "
                "(pin the whole process externally with taskset if needed)")
    if args.capture_cpu is not None:
        rest = os.sched_getaffinity(0) - {args.capture_cpu}
        if not rest:
            p.error(f"--capture-cpu {args.capture_cpu} would leave no cores for the process")
        os.sched_setaffinity(0, rest)
    n_sensors = len(args.serial or args.zmq)

    intensity_rgb = [None] * n_sensors
    if args.intensity_r is not None:
        reds = args.intensity_r
        if len(reds) == 1:
            reds = reds * n_sensors
        if len(reds) != n_sensors:
            p.error(f"--intensity-r takes 1 or {n_sensors} values, got {len(args.intensity_r)}")
        intensity_rgb = [(r, 15, 15) for r in reds]

    if args.zmq:
        from touch.real.digit_zmq_client import RemoteDigitSensor

        endpoints = [(e.rsplit(":", 1)[0], int(e.rsplit(":", 1)[1])) for e in args.zmq]
        print(f"Connecting to ZMQ server(s): {args.zmq} ...")
        sensors = [RemoteDigitSensor(host=h, port=port) for h, port in endpoints]
        for i, s in enumerate(sensors):
            s.connect()
            if intensity_rgb[i] is not None:
                s.set_intensity_rgb(*intensity_rgb[i])
            print(f"  Sensor {i} ({s.get_serial()}) connected.")
        serials = [s.get_serial() for s in sensors]
    elif args.stock:
        # Stock digit_interface capture, as the Sparsh force-field demo uses it:
        # blocking get_frame() from the caller's thread, no background capture.
        # DigitSensor is used only for its sysfs device discovery (stock
        # DigitHandler needs the udev daemon, unavailable in the container).
        print(f"Connecting to sensor(s) via stock Digit: {args.serial} ...")
        sensors = []
        for i, s in enumerate(args.serial):
            digit = DigitSensor(serial=s)._make_digit()
            digit.connect()
            if intensity_rgb[i] is not None:
                digit.set_intensity_rgb(*intensity_rgb[i])
            if args.fps is not None:
                digit.set_fps(args.fps)
            print(f"  Sensor {i} ({s}) connected (stock, fps={digit.fps}).")
            sensors.append(digit)
        serials = list(args.serial)
    else:
        print(f"Connecting to sensor(s): {args.serial} ...")
        sensors = [DigitSensor(serial=s, intensity_rgb=intensity_rgb[i],
                               capture_cpu=args.capture_cpu, fps=args.fps)
                   for i, s in enumerate(args.serial)]
        for i, s in enumerate(sensors):
            s.connect()
            print(f"  Sensor {i} ({s.get_serial()}) connected.")
        serials = [s.get_serial() for s in sensors]
    out_root = args.out or Path("recordings") / f"digit_frames_{datetime.now():%Y%m%d_%H%M%S}"
    out_dirs = [out_root / s for s in serials]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
    print(f"Recording {args.num_frames} frames per sensor to {out_root}")

    model, builders, dummy_input = None, None, None
    if args.sparsh in ("full", "predict"):
        import torch
        from touch.force.sparsh.digit_force_estimator import SparshForceEstimatorProcess

        task_checkpoint = sorted(args.ckpt_dir.glob("*.pth"))[-1]
        encoder_checkpoint = args.ckpt_dir / "dino_vitbase.ckpt"
        print(f"\nLoading Sparsh model ({task_checkpoint.name}) ...")
        model = SparshForceEstimatorProcess(
            task_checkpoint=task_checkpoint,
            encoder_checkpoint=encoder_checkpoint,
        )
        print(f"  {model}")
        dummy_input = torch.zeros(1, 6, 224, 224)
    if args.sparsh in ("full", "build"):
        from touch.force.sparsh.digit_inputs_builder import SparshInputBuilder

        print("Capturing background ...")
        builders = [SparshInputBuilder(sensor=s) for s in sensors]
        print("  Ready.")

    counts = [0] * len(sensors)
    last_fp = [None] * len(sensors)
    ts_files = [open(d / "timestamps.csv", "w") for d in out_dirs]
    for f in ts_files:
        f.write("frame,t_sec\n")

    t0 = time.perf_counter()
    try:
        while any(c < args.num_frames for c in counts):
            got_new = False
            for i, sensor in enumerate(sensors):
                if counts[i] >= args.num_frames:
                    continue
                frame = sensor.get_frame()
                if frame is None:
                    continue
                # get_frame() returns the capture thread's cached frame — dedupe
                # so 600 files means 600 distinct camera frames, not re-reads.
                fp = hashlib.sha1(frame.tobytes()).hexdigest()
                if fp == last_fp[i]:
                    continue
                got_new = True
                last_fp[i] = fp
                cv2.imwrite(str(out_dirs[i] / f"frame_{counts[i]:04d}.png"), frame)
                ts_files[i].write(f"{counts[i]},{time.perf_counter() - t0:.6f}\n")
                if builders is not None:
                    inputs = builders[i].get_model_inputs()
                if model is not None:
                    x = inputs["image_bg"].unsqueeze(0) if builders is not None else dummy_input
                    model.predict(x, mode="normal")
                counts[i] += 1
                if counts[i] % 50 == 0:
                    print(f"  [{serials[i]}] {counts[i]}/{args.num_frames}")
            if not got_new:
                # No fresh frame this pass — yield instead of busy-spinning,
                # which under an RT scheduling policy would starve lower-
                # priority tasks (including PREEMPT_RT irq threads).
                time.sleep(0.002)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        elapsed = time.perf_counter() - t0
        for f in ts_files:
            f.close()
        for s in sensors:
            s.disconnect()
        if model is not None:
            model.close()
        for serial, c in zip(serials, counts):
            print(f"[{serial}] saved {c} frames ({c / max(elapsed, 1e-6):.1f} fps) "
                  f"to {out_root / serial}")


if __name__ == "__main__":
    main()
