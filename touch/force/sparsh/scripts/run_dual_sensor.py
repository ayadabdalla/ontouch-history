#!/usr/bin/env python3
"""
Run SparshForceController with two remote DIGIT sensors.

Both ZMQ servers run on one host <digit-host>:
    sensor 0 → pub <digit-host>:9100  rep <digit-host>:9101
    sensor 1 → pub <digit-host>:9200  rep <digit-host>:9201

Usage:
    python run_dual_sensor.py
    python run_dual_sensor.py --host <digit-host> --ports 9100 9200
    python run_dual_sensor.py --combination max
"""

import argparse
from pathlib import Path

from hardware.robot.franka_rpc_client import FrankaRPCClient, DEFAULT_ROBOT_URL
from touch.force.sparsh.digit_inputs_builder import SparshInputBuilder
from touch.force.sparsh.digit_force_controller import SparshForceController
from touch.force.sparsh.digit_force_estimator import SparshForceEstimatorProcess
from touch.real.digit_zmq_client import RemoteDigitSensor

CKPT_DIR = Path("/mnt/dataset_drive/ayad/models/sparsh/checkpoints")

FORCE_PARAMS = {
    "kp_slow": 0.0025,
    "kp_fast": 2,
    "kd": 0.001,
    "target_mean_normal": 0.061 + 0.0020,
    "target_max_normal": 0.061 + 0.0020,
    "target_mean_shear": 0.03 + 0.0042,
    "target_max_shear": 0.25 + 0.03,
    "delta_mean_shear_error_threshold": 0.005,
    "delta_max_shear_error_threshold": 0.03,
    "error_threshold": 0.003,
}


def main():
    p = argparse.ArgumentParser(description="Dual-sensor Sparsh force demo")
    p.add_argument("--host", default="localhost", help="Host of the machine running both ZMQ servers")
    p.add_argument("--ports", type=int, nargs=2, default=[9100, 9200], metavar="PORT",
                   help="Ports for sensor 0 and sensor 1 (default: 9100 9200)")
    p.add_argument("--combination", default="min",
                   choices=["min", "max", "average", "sum", "concat", "separate"],
                   help="How to merge outputs across sensors (default: min)")
    p.add_argument("--robot-url", default=DEFAULT_ROBOT_URL,
                   help="Robot RPC server URL (default: $ONTOUCH_ROBOT_URL)")
    p.add_argument("--no-robot", action="store_true",
                   help="Disable robot/gripper control (observation only)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Exit after this many steps (default: run until stabilized)")
    args = p.parse_args()

    task_checkpoint = sorted(CKPT_DIR.glob("*.pth"))[-1]
    encoder_checkpoint = CKPT_DIR / "dino_vitbase.ckpt"
    print(f"Task checkpoint:    {task_checkpoint.name}")
    print(f"Encoder checkpoint: {encoder_checkpoint.name}")

    print(f"\nConnecting to sensors on {args.host} ports {args.ports} ...")
    digit_sensors = [
        RemoteDigitSensor(host=args.host, port=port)
        for port in args.ports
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
