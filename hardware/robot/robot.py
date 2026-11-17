import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import time

# from rcsss.control.utils import load_creds_fr3_desk
from core.transforms import rt2hom

# Constants
WORLD_to_ROBOTONE = rt2hom(np.eye(3), [0.45, -0.01, 0])
WORLD_to_ROBOTTWO = rt2hom(np.diag([-1, -1, 1]), [0.6, 0.01, 0])
FIXED_ROBOT_ORN = [0, np.pi, 0]
ROBOT_IP = os.environ.get("ONTOUCH_FRANKA_IP", "")  # Franka control-box IP; set ONTOUCH_FRANKA_IP
URDF_PATH = None
HOME_POSE_JS = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])  # joint space
HOME_POSE_TQ = np.array([
    3.06798583e-01, -2.37172914e-06, 4.86532404e-01, 9.99999903e-01,
    6.46667196e-06, -4.38985350e-04, 2.62289414e-05
])  # translation and quaternion
HOME_POSE_MATRIX = np.array([
    [9.99999615e-01, 1.29563709e-05, -8.77970277e-04, 3.06798583e-01],
    [1.29103144e-05, -9.99999999e-01, -5.24635553e-05, -2.37172914e-06],
    [-8.77970955e-04, 5.24522002e-05, -9.99999613e-01, 4.86532404e-01],
    [0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00],
])

def home_robot(sim_env):
    """
    Move the robot immediately to the home position with maximum speed.
    This function is designed to work on simulation environments. It commands
    the robot to move to its home position as quickly as possible and then 
    steps the simulation until the robot reaches the desired position.
    Parameters:
    sim_env (object): The simulation environment containing the robot.
    """

    """Move robot immediately to home position with maximum speed."""
    sim_env.unwrapped.robot.move_home()
    sim_env.get_wrapper_attr("sim").step_until_convergence()


def generate_step_orientation(roll, tilt_angle, angular_step):
    """
    Generate a sequence of rotations(orns) for a robot to look at an object downwards with a specified tilt angle.
    The robot starts looking vertically downwards, which is reflected by the pitch. The circle positions is assumed to be in a clockwise direction.
    The robot rotates in an RPY (Roll-Pitch-Yaw) relative order:
    - Roll is around the z-axis
    - Pitch is around the y-axis
    - Yaw is around the x-axis
    This function generates a sequence of rotations to be used by the robot along with a sequence of positions that draws a circle.
    Parameters:
    roll (float): The roll angle (rotation around the z-axis).
    tilt_angle (float): The tilt angle for the robot to look downwards.
    angular_step (float): The step size for the angular increments.
    Returns:
    np.ndarray: An array of shape (N, 4) where each row contains [yaw, pitch, roll, quadrant].

    """
    ORN_array = []

    yaw = 0
    pitch = tilt_angle + np.pi
    quadrant = 2  # -ve x, +ve y
    while yaw >= -tilt_angle and pitch - np.pi >= 0:
        ORN_array.append([yaw, pitch, roll, quadrant])
        yaw -= angular_step
        pitch -= angular_step

    yaw = -tilt_angle
    pitch = 0 + np.pi
    quadrant = 3  # +ve x, +ve y
    while yaw <= 0 and pitch - np.pi >= -tilt_angle:
        ORN_array.append([yaw, pitch, roll, quadrant])
        yaw += angular_step
        pitch -= angular_step

    yaw = 0
    pitch = -tilt_angle + np.pi
    quadrant = 0  # +ve x, -ve y
    while yaw <= tilt_angle and pitch - np.pi <= 0:
        ORN_array.append([yaw, pitch, roll, quadrant])
        yaw += angular_step
        pitch += angular_step

    yaw = tilt_angle
    pitch = 0 + np.pi
    quadrant = 1  # -ve x, -ve y
    while yaw >= 0 and pitch - np.pi <= tilt_angle:
        ORN_array.append([yaw, pitch, roll, quadrant])
        yaw -= angular_step
        pitch += angular_step


    return np.array(ORN_array, dtype=np.float64)


def generate_step_pos(
    pos, r, pos_initial_angle, steps_nu, disturbance_step=None
):
    """
    Generate an array of positions in a circular pattern with optional disturbances.
    Parameters:
    pos (list or array-like): The initial position [x, y, z].
    r (float): The radius of the circle.
    pos_initial_angle (float): The initial angle in radians. It adjusts the starting position of the circle(which quadrant arc to start from).
    steps_nu (int): The number of steps to divide the circle into.
    disturbance_step (float, optional): The magnitude of the disturbance to apply in the x, y, and z directions.
                                        If None, no disturbances are applied. Default is None.
    Returns:
    np.ndarray: An array of shape (steps_nu * (1 + 6 * disturbance_step), 4) containing the generated positions.
                Each position is represented as [x, y, z, 1].
    """
    pos_angle = pos_initial_angle
    pos_array = []
    pos_angular_step = 2 * np.pi / steps_nu
    print(f"pos_angular_step: {pos_angular_step}")
    for _ in range(steps_nu):
        # no disturbances
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle),
                pos[2],
                1,
            ]
        )
        if disturbance_step is not None:
            # z-disturbances
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle),
                    pos[1] - r * np.sin(pos_angle),
                    pos[2] + disturbance_step,
                    1,
                ]
            )
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle),
                    pos[1] - r * np.sin(pos_angle),
                    pos[2] - disturbance_step,
                    1,
                ]
            )
            # y-disturbances
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle),
                    pos[1] - r * np.sin(pos_angle) + disturbance_step,
                    pos[2],
                    1,
                ]
            )
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle),
                    pos[1] - r * np.sin(pos_angle) - disturbance_step,
                    pos[2],
                    1,
                ]
            )
            # x-disturbances
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle) + disturbance_step,
                    pos[1] - r * np.sin(pos_angle),
                    pos[2],
                    1,
                ]
            )
            pos_array.append(
                [
                    pos[0] + r * np.cos(pos_angle) - disturbance_step,
                    pos[1] - r * np.sin(pos_angle),
                    pos[2],
                    1,
                ]
            )
        pos_angle += pos_angular_step
    return np.array(pos_array, dtype=np.float64)


def wait_until_stable_joint_velocities(robot):
    # wait for joint velocity to be very close to 0
    while True:
        if np.all(np.abs(robot.get_joint_velocity()) < 3e-3):
            break
        time.sleep(0.1)
