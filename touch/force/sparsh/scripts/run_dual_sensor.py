#!/usr/bin/env python3
"""
Run SparshForceController with two remote DIGIT sensors.

Both RPC servers run inside container unruffled_hershel on host 172.29.5.22.
Ports are forwarded from the host via socat:
    socat TCP-LISTEN:9100,fork TCP:172.17.0.2:9100 &
    socat TCP-LISTEN:9200,fork TCP:172.17.0.2:9200 &

    sensor 0 → 172.29.5.22:9100
    sensor 1 → 172.29.5.22:9200

Usage:
    python run_dual_sensor.py
    python run_dual_sensor.py --host 172.29.5.22 --ports 9100 9200
    python run_dual_sensor.py --combination max
"""

import argparse
from pathlib import Path

from hardware.robot.rpc_client import RPCClient
from touch.force.sparsh.digit_inputs import SparshInputBuilder
from touch.force.sparsh.digit_force_estimation import SparshForceController
from touch.force.sparsh.force_estimator import SparshForceEstimator
from touch.real.digit_rpc_client import RemoteDigitSensor

CKPT_DIR = Path("/mnt/dataset_drive/ayad/models/sparsh/checkpoints")

FORCE_PARAMS = {
    "kp_slow": 0.0025,
    "kp_fast": 2,
    "kd": 0.001,
    "target_normal_max": 2 * (0.061 + 0.0020),
    "target_shear_mean": 2 * (0.03 + 0.0042),
    "target_shear_max": 2 * (0.25 + 0.03),
    "delta_error_threshold": 0.005,
    "delta_shear_error_threshold": 0.03,
    "error_threshold": 0.003,
}


def main():
    p = argparse.ArgumentParser(description="Dual-sensor Sparsh force demo")
    p.add_argument("--host", default="172.29.5.22", help="Host IP of the machine running both RPC servers")
    p.add_argument("--ports", type=int, nargs=2, default=[9100, 9200], metavar="PORT",
                   help="Ports for sensor 0 and sensor 1 (default: 9100 9200)")
    p.add_argument("--combination", default="min",
                   choices=["min", "max", "average", "sum", "concat", "separate"],
                   help="How to merge outputs across sensors (default: min)")
    p.add_argument("--robot-url", default="http://10.42.0.175:9000/RPC2",
                   help="Robot RPC server URL (default: http://10.42.0.175:9000/RPC2)")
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
    force_model = SparshForceEstimator(
        task_checkpoint=task_checkpoint,
        encoder_checkpoint=encoder_checkpoint,
    )
    print(f"  {force_model}")

    robot = None
    if not args.no_robot:
        print(f"\nConnecting to robot at {args.robot_url} ...")
        robot = RPCClient(args.robot_url)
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


if __name__ == "__main__":
    main()
