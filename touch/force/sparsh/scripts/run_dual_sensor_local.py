#!/usr/bin/env python3
"""
Run SparshForceController with two locally-connected DIGIT sensors.

Both sensors must be plugged into USB on this machine. Pass their serial
numbers (printed on the sensor or via `digit_interface list`).

Usage:
    python run_dual_sensor_local.py --serials D20001 D20002
    python run_dual_sensor_local.py --serials D20001 D20002 --combination max
    python run_dual_sensor_local.py --serials D20001 D20002 --intensity-r-0 10 --intensity-r-1 5
"""

import argparse
from pathlib import Path

from hardware.robot.franka_rpc_client import FrankaRPCClient
from touch.force.sparsh.digit_inputs_builder import SparshInputBuilder
from touch.force.sparsh.digit_force_controller import SparshForceController
from touch.force.sparsh.digit_force_estimator import SparshForceEstimatorProcess
from touch.real.digit import DigitSensor

CKPT_DIR = Path("/models/sparsh/checkpoints")

FORCE_PARAMS = {
    "kp_slow": 0.0025,
    "kp_fast": 2,
    "kd": 0.001,
    "target_mean_normal": 0.061 + 0.0055,
    "target_max_normal": 0.061 + 0.0055,
    "target_mean_shear": 0.03 + 0.0042,
    "target_max_shear": 0.25 + 0.03,
    "delta_mean_shear_error_threshold": 0.005,
    "delta_max_shear_error_threshold": 0.03,
    "error_threshold": 0.003,
}


def main():
    p = argparse.ArgumentParser(description="Dual-sensor Sparsh force demo (local USB)")
    p.add_argument("--serials", nargs=2, required=True, metavar="SERIAL",
                   help="Serial numbers of sensor 0 and sensor 1 (e.g. D20001 D20002)")
    p.add_argument("--combination", default="min",
                   choices=["min", "max", "average", "sum", "concat", "separate"],
                   help="How to merge outputs across sensors (default: min)")
    p.add_argument("--robot-url", default="http://10.42.0.175:9000/RPC2",
                   help="Robot RPC server URL (default: http://10.42.0.175:9000/RPC2)")
    p.add_argument("--no-robot", action="store_true",
                   help="Disable robot/gripper control (observation only)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Exit after this many steps (default: run until stabilized)")
    p.add_argument("--intensity-r-0", type=int, metavar="0-15", help="LED red intensity for sensor 0")
    p.add_argument("--intensity-g-0", type=int, metavar="0-15", help="LED green intensity for sensor 0")
    p.add_argument("--intensity-b-0", type=int, metavar="0-15", help="LED blue intensity for sensor 0")
    p.add_argument("--intensity-r-1", type=int, metavar="0-15", help="LED red intensity for sensor 1")
    p.add_argument("--intensity-g-1", type=int, metavar="0-15", help="LED green intensity for sensor 1")
    p.add_argument("--intensity-b-1", type=int, metavar="0-15", help="LED blue intensity for sensor 1")
    args = p.parse_args()

    intensity_rgb = [None, None]
    for idx in range(2):
        r = getattr(args, f"intensity_r_{idx}")
        g = getattr(args, f"intensity_g_{idx}")
        b = getattr(args, f"intensity_b_{idx}")
        if any(v is not None for v in (r, g, b)):
            intensity_rgb[idx] = (
                r if r is not None else 15,
                g if g is not None else 15,
                b if b is not None else 15,
            )

    task_checkpoint = sorted(CKPT_DIR.glob("*.pth"))[-1]
    encoder_checkpoint = CKPT_DIR / "dino_vitbase.ckpt"
    print(f"Task checkpoint:    {task_checkpoint.name}")
    print(f"Encoder checkpoint: {encoder_checkpoint.name}")

    print(f"\nConnecting to sensors {args.serials} ...")
    digit_sensors = [
        DigitSensor(serial=serial, intensity_rgb=intensity_rgb[i])
        for i, serial in enumerate(args.serials)
    ]
    for i, s in enumerate(digit_sensors):
        s.connect()
        print(f"  Sensor {i} connected — serial: {s.get_serial()}")

    print("\nLoading Sparsh model ...")
    force_model = SparshForceEstimatorProcess(
        task_checkpoint=task_checkpoint,
        encoder_checkpoint=encoder_checkpoint,
    )
    print(f"  {force_model}")

    robot = None
    if not args.no_robot:
        print(f"\nConnecting to robot at {args.robot_url} ...")
        robot = FrankaRPCClient(args.robot_url)
        robot.call("set_guiding_mode", True)
        print("  Robot connected.")

    builders = [SparshInputBuilder(sensor=s) for s in digit_sensors]

    controller = SparshForceController(
        force_model=force_model,
        sensors=builders,
        robot=robot,
        force_controller_parameters=FORCE_PARAMS,
        sensor_combination_method=args.combination,
    )

    try:
        controller.run(max_steps=args.max_steps)
    finally:
        for s in digit_sensors:
            s.disconnect()
        force_model.close()


if __name__ == "__main__":
    main()
