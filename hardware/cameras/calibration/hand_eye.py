import os
import numpy as np

from core.transforms import inverse_transform
from hardware.robot.utils import parse_pose_from_fci_info
from hardware.robot.robot import WORLD_to_ROBOTONE, WORLD_to_ROBOTTWO

_calibration_dir = os.path.dirname(os.path.abspath(__file__))


def parse_marker_to_camera(input_str: str) -> np.ndarray:
    """Parse a 4x4 marker-to-camera transform from a text string."""
    matrix_str = input_str.replace("[", "").replace("]", "").replace("\n", "")
    return np.array(matrix_str.split(), dtype=float).reshape(4, 4)


def compute_fixed_extrinsics(camera_name: str, i: int = 0) -> np.ndarray:
    camera_name = camera_name.split("_")[0]
    marker_txt = open(f"{_calibration_dir}/marker_pose_{camera_name}_{i}.txt").read()
    return parse_marker_to_camera(marker_txt)


def compute_wrist_camera_extrinsics(camera_name: str, i: int = 0, wrist_id: int = 1) -> np.ndarray:
    camera_name = camera_name.split("_", 1)[0]
    marker_txt = open(f"{_calibration_dir}/marker_pose_{camera_name}_{i}.txt").read()
    robot_pose_txt = open(f"{_calibration_dir}/robot_pose_{camera_name}_{i}.txt").read()
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_marker = inverse_transform(marker_to_camera)
    marker_to_robot = WORLD_to_ROBOTONE if wrist_id == 1 else WORLD_to_ROBOTTWO
    ee_to_robot = parse_pose_from_fci_info(robot_pose_txt)
    robot_to_ee = inverse_transform(ee_to_robot)
    return robot_to_ee @ marker_to_robot @ camera_to_marker
