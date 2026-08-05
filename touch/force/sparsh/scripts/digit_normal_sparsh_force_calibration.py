#!/usr/bin/env python3
"""Stream per-sensor normal force statistics for calibration and stability checks.

Usage:
    python stream_normal_force.py --serial D20866
    python stream_normal_force.py --serial D20866 D20955
    python stream_normal_force.py --serial D20866 D20955 --intensity-r 10 5
    python stream_normal_force.py --serial D20866 --no-display
    python stream_normal_force.py --zmq localhost:9100 localhost:9102

With --zmq, frames come from digit_zmq_server.py processes (run locally with
taskset on reserved cores) instead of in-process USB capture — the process
boundary keeps this script's Sparsh/GUI load from corrupting the DIGIT stream,
which shares the GIL with in-process capture no matter the CPU affinity.
"""

import argparse
import os
import time
from collections import deque
from pathlib import Path
import csv
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image

from touch.force.sparsh.digit_force_controller import SparshForceController
from touch.force.sparsh.digit_inputs_builder import SparshInputBuilder, compute_diff
from touch.force.sparsh.digit_force_estimator import SparshForceEstimatorProcess
from touch.real.digit import DigitSensor
from hardware.robot.franka_rpc_client import FrankaRPCClient


CKPT_DIR = Path("/models/sparsh/checkpoints")
CONTACT_THRESHOLD = 0.017   # avg-image std-dev below this → no contact
DISPLAY_SIZE = (240, 320)   # (W, H) for each panel — matches the portrait-rotated Sparsh input aspect
MASK_BORDER, MASK_RATIO, MASK_CLIP = 15, 1.0, 50   # same constants SparshForceController.run() uses
GRIPPER_INCREMENT = 0.002


serial_numbers = {
    0: "D20866",
    1: "D20955",
}

def _bg_template(builder: SparshInputBuilder, model: SparshForceEstimatorProcess) -> torch.Tensor:
    """Per-sensor background template used to mask the raw normal-force prediction."""
    bg = compute_diff(builder.bg, builder.bg)
    bg_pil = Image.fromarray(bg)
    bg_t = builder.transform_resize(bg_pil).unsqueeze(0)
    bg_t = torch.cat([bg_t, bg_t], dim=1)
    outputs = model.predict(bg_t)
    return SparshForceController._normalize_image(outputs["normal"]).squeeze()


def _to_heatmap(normal_arr: np.ndarray) -> np.ndarray:
    arr = (normal_arr * 255).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(arr, DISPLAY_SIZE), cv2.COLORMAP_INFERNO)


def main():
    p = argparse.ArgumentParser(description="Stream Sparsh normal force for calibration")
    p.add_argument("--serial", nargs="+", metavar="SERIAL",
                   help="Sensor serial(s), e.g. D20866 or D20866 D20955 (direct USB capture)")
    p.add_argument("--zmq", nargs="+", metavar="HOST:PORT",
                   help="Read frames from digit_zmq_server.py endpoint(s) instead of USB, "
                        "e.g. localhost:9100 localhost:9102 (mutually exclusive with --serial)")
    p.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR,
                   help=f"Dir with *.pth task checkpoint and dino_vitbase.ckpt (default: {CKPT_DIR})")
    p.add_argument("--no-display", action="store_true",
                   help="Disable cv2 window — print stats only")
    p.add_argument("--contact-threshold", type=float, default=CONTACT_THRESHOLD,
                   help=f"Image std-dev below which sensor is considered not in contact (default: {CONTACT_THRESHOLD})")
    p.add_argument("--intensity-r", type=int, nargs="+", metavar="0-15",
                   help="LED red intensity per sensor, in --serial order; a single value applies "
                        "to all sensors (green/blue stay at 15)")
    p.add_argument("--capture-cpu", type=int, metavar="CORE",
                   help="Reserve this CPU core for the sensor capture threads: the rest of the "
                        "process moves to the other cores and capture pins itself there — "
                        "prevents frame corruption under CPU load")
    p.add_argument("--fps", type=int, choices=[30, 60],
                   help="Stream frame rate (QVGA supports 60 and 30; default 60). Lower fps "
                        "halves the USB traffic — fewer packet drops under load "
                        "(only with --serial)")
    p.add_argument("--robot-url",type=str,default="http://10.42.0.175:9000/RPC2",help="Franka RPC server URL",)
    p.add_argument("--log-dir",type=Path,default=Path("force_logs"),help="Directory for synchronized force CSV logs",)
    p.add_argument(
    "--fruit",
    type=str,
    default=None,
    help="Optional fruit name. When provided, outputs are saved under "
         "<log-dir>/<fruit-name>/",
)
    args = p.parse_args()

    if bool(args.serial) == bool(args.zmq):
        p.error("give exactly one of --serial (USB capture) or --zmq (server capture)")
    if args.capture_cpu is not None and args.zmq:
        p.error("--capture-cpu only applies to direct USB capture (--serial)")
    if args.fps is not None and args.zmq:
        p.error("--fps only applies to direct USB capture (--serial); set it on the server")

    print(f"\nConnecting to robot at {args.robot_url} ...")
    robot = FrankaRPCClient(args.robot_url)


    try:
        initial_gripper_width = float(
            robot.call("get_gripper_width")["gripper_width"]
        )
        print(
            f"Initial gripper width: "
            f"{initial_gripper_width:.6f}"
        )
    except Exception as error:
        print(f"Could not read initial gripper width: {error}")
        initial_gripper_width = None


    n_sensors = len(args.serial or args.zmq)

    if args.capture_cpu is not None:
        rest = os.sched_getaffinity(0) - {args.capture_cpu}
        if not rest:
            p.error(f"--capture-cpu {args.capture_cpu} would leave no cores for the process")
        os.sched_setaffinity(0, rest)

    intensity_rgb = [None] * n_sensors
    if args.intensity_r is not None:
        reds = args.intensity_r
        if len(reds) == 1:
            reds = reds * n_sensors
        if len(reds) != n_sensors:
            p.error(f"--intensity-r takes 1 or {n_sensors} values, got {len(args.intensity_r)}")
        intensity_rgb = [(r, 15, 15) for r in reds]

    task_checkpoint = sorted(args.ckpt_dir.glob("*.pth"))[-1]
    encoder_checkpoint = args.ckpt_dir / "dino_vitbase.ckpt"
    print(f"Task checkpoint:    {task_checkpoint.name}")
    print(f"Encoder checkpoint: {encoder_checkpoint.name}")

    if args.zmq:
        from touch.real.digit_zmq_client import RemoteDigitSensor

        endpoints = [(e.rsplit(":", 1)[0], int(e.rsplit(":", 1)[1])) for e in args.zmq]
        print(f"\nConnecting to ZMQ server(s): {args.zmq} ...")
        sensors = [RemoteDigitSensor(host=h, port=port) for h, port in endpoints]
    else:
        print(f"\nConnecting to sensor(s): {args.serial} ...")
        breakpoint()
        sensors = [DigitSensor(serial=s, intensity_rgb=intensity_rgb[i],
                               capture_cpu=args.capture_cpu, fps=args.fps)
                   for i, s in enumerate(args.serial)]
    for i, s in enumerate(sensors):
        s.connect()
        if args.zmq and intensity_rgb[i] is not None:
            s.set_intensity_rgb(*intensity_rgb[i])
        print(f"  Sensor {i} ({s.get_serial()}) connected.")

    print("\nLoading Sparsh model ...")
    model = SparshForceEstimatorProcess(
        task_checkpoint=task_checkpoint,
        encoder_checkpoint=encoder_checkpoint,
    )
    print(f"  {model}")

    print("\nCapturing background ...")
    builders = [SparshInputBuilder(sensor=s) for s in sensors]
    bg_templates = [_bg_template(b, model) for b in builders]
    print("  Ready.\n")

    img_buffers = [deque(maxlen=5) for _ in sensors]

    print("Starting range calibration … Please do not touch the sensors.")
    for _ in range(5):
        for i, builder in enumerate(builders):
            inputs = builder.get_model_inputs()
            digit_frame = cv2.cvtColor(
                inputs["current_image_color"],
                cv2.COLOR_RGB2BGR,
            )
            img_fg = inputs["image"][0:3].permute(1, 2, 0).cpu().numpy()
            img_fg = cv2.GaussianBlur(img_fg, (5, 5), 0)
            img_buffers[i].append(img_fg)
        time.sleep(0.1)

    fps_buf: deque = deque(maxlen=30)
    t_last = time.perf_counter()

    col_w = 38
    header = "  ".join(
        f"{'sensor_'+str(i)+' max':>10}  {'mean':>8}  {'std':>8}  {'contact':>7}"
        for i in range(len(sensors))
    )
    print(f"{'fps':>6}  {header}")
    print("-" * (8 + col_w * len(sensors)))
    print("Press Ctrl-C or 'q' in the display window to quit.\n")

    #creating a log file, initializing it here
    # Create the log directory and initialize the CSV file
    log_dir = args.log_dir

    if args.fruit:
        fruit_name = args.fruit.strip().replace(" ", "_")

        if not fruit_name:
            p.error("--fruit must contain a valid fruit name")

        log_dir = log_dir / fruit_name

    log_dir.mkdir(parents=True, exist_ok=True)

    experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_files_dir = log_dir / "log_files"
    digit_frames_dir = log_dir / "digit_frames"

    log_files_dir.mkdir(parents=True, exist_ok=True)
    digit_frames_dir.mkdir(parents=True, exist_ok=True)

    log_file_path = log_files_dir / f"force_log_{experiment_name}.csv"

    digit_frame_dir = digit_frames_dir / f"digit_frames_{experiment_name}"
    digit_frame_dir.mkdir(parents=True, exist_ok=True)

    for sensor_index in range(len(sensors)):
        sensor_frame_dir = digit_frame_dir / f"sensor_{sensor_index}"
        sensor_frame_dir.mkdir(parents=True, exist_ok=True)

    print(f"DIGIT frames will be saved to: {digit_frame_dir}")

    log_file = open(log_file_path, mode="w", newline="")
    writer = csv.writer(log_file)

    header_row = [
        "elapsed_time",
        "reading_number",
        "step_number",
        "gripper_width",
    ]

    header_row += [
        f"sensor_{i}_max"
        for i in range(len(sensors))
    ]

    header_row += [
        f"sensor_{i}_mean"
        for i in range(len(sensors))
    ]

    header_row += [
        f"sensor_{i}_std"
        for i in range(len(sensors))
    ]

    header_row += [
        f"sensor_{i}_contact"
        for i in range(len(sensors))
    ]

    writer.writerow(header_row)
    log_file.flush()

    print(f"Force log will be saved to: {log_file_path}")
    experiment_start = time.perf_counter()

    reading_number = 0
    step_number = 0

    previous_gripper_width = initial_gripper_width

    try:
        while True:
            row_parts = []
            panels = []
            elapsed_time = time.perf_counter() - experiment_start

            try:
                current_gripper_width = float(
                    robot.call("get_gripper_width")["gripper_width"]
                )
            except Exception as error:
                current_gripper_width = None
                print(f"\nCould not read gripper width: {error}")
                
                
            if current_gripper_width is not None:
                if previous_gripper_width is None:
                    previous_gripper_width = current_gripper_width

                elif abs(
                    current_gripper_width - previous_gripper_width
                ) > 0.0005:

                    step_number += 1

                    print(
                        f"\nStep {step_number}: gripper width changed "
                        f"from {previous_gripper_width:.6f} "
                        f"to {current_gripper_width:.6f}"
                    )

                    previous_gripper_width = current_gripper_width
            sensor_max_values = []
            sensor_mean_values = []
            sensor_std_values = []
            sensor_contact_values = []
                                        


            for i, (builder, buf) in enumerate(zip(builders, img_buffers)):
                inputs = builder.get_model_inputs()
                digit_frame = cv2.cvtColor(
                    inputs["current_image_color"],
                    cv2.COLOR_RGB2BGR,
                )

                img_fg = inputs["image"][0:3].permute(1, 2, 0).cpu().numpy()
                img_fg = cv2.GaussianBlur(img_fg, (5, 5), 0)
                buf.append(img_fg)
                avg_std = np.mean(np.array(buf), axis=0).std()
                in_contact = avg_std > args.contact_threshold

                x_bg = inputs["image_bg"].unsqueeze(0)
                out = model.predict(x_bg, mode="normal")
                normal_unmask = SparshForceController._normalize_image(out["normal"])
                if normal_unmask.mean() > 0.4:
                    normal_unmask = 1.0 - normal_unmask

                mask = SparshForceController._normal2mask(
                    normal_unmask, bg_templates[i], MASK_BORDER, MASK_RATIO, MASK_CLIP
                )
                if not in_contact:
                    mask = torch.zeros_like(mask)

                n = (normal_unmask * mask).cpu().numpy().squeeze()
                n = cv2.dilate(n, np.ones((5, 5), np.uint8), iterations=3)
                n = cv2.erode(n, np.ones((5, 5), np.uint8), iterations=2)
                n = cv2.GaussianBlur(n, (15, 15), 0)
                normal_max = float(n.max())
                normal_mean = float(n.mean())
                normal_std = float(n.std())
                contact_value = int(in_contact)
                frame_filename = (
                    f"sensor_{i}_reading_{reading_number:06d}.png"
                )

                cv2.imwrite(
                    str(digit_frame_dir / f"sensor_{i}" / frame_filename),
                    digit_frame,
                )

                sensor_max_values.append(normal_max)
                sensor_mean_values.append(normal_mean)
                sensor_std_values.append(normal_std)
                sensor_contact_values.append(contact_value)
                row_parts.append(
                    f"{normal_max:>10.4f}  {normal_mean:>8.4f}  {normal_std:>8.4f}  "
                    f"{'YES' if in_contact else 'no':>7}"
                )

                if not args.no_display:
                    # Raw sensor image (RGB → BGR for cv2)
                    raw = digit_frame.copy()
                    raw = cv2.resize(raw, DISPLAY_SIZE)
                    heatmap = _to_heatmap(n)
                    label_raw = f"Sensor {i}"
                    label_heat = f"Normal {i}  max={normal_max:.3f}"
                    for panel, label in ((raw, label_raw), (heatmap, label_heat)):
                        cv2.putText(panel, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.extend([raw, heatmap])
            log_row = [
            elapsed_time,
            reading_number,
            step_number,
            current_gripper_width,
        ]

            log_row += sensor_max_values
            log_row += sensor_mean_values
            log_row += sensor_std_values
            log_row += sensor_contact_values

            writer.writerow(log_row)

            reading_number += 1

            if reading_number % 30 == 0:
                log_file.flush()

            now = time.perf_counter()
            fps_buf.append(1.0 / max(now - t_last, 1e-6))
            t_last = now
            fps = float(np.mean(fps_buf))

            print(f"\r{fps:>6.1f}  {'  '.join(row_parts)}", end="", flush=True)

            if not args.no_display:
                cv2.imshow("Normal Force", np.hstack(panels))

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("o") or key == ord("c"):
                    try:
                        current_width = robot.call(
                            "get_gripper_width"
                        )["gripper_width"]

                        if key == ord("o"):
                            new_width = current_width + GRIPPER_INCREMENT
                            action = "Opening"
                        else:
                            new_width = current_width - GRIPPER_INCREMENT
                            action = "Closing"

                        result = robot.call(
                            "set_gripper_width",
                            new_width,
                        )

                        print(
                            f"\n{action} gripper: "
                            f"{current_width:.4f} -> {new_width:.4f}"
                        )
                        print(result)

                    except Exception as error:
                        print(f"\nGripper control error: {error}")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        log_file.flush()
        log_file.close()   # Output log file gets saved here
        print(f"\nForce log saved to: {log_file_path}")  
        cv2.destroyAllWindows()
        for s in sensors:
            s.disconnect()
        model.close()
        print("Sensors disconnected.")


if __name__ == "__main__":
    main()
