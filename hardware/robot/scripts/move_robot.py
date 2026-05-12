import logging
import sys
import time
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path
from scipy.spatial.transform import Rotation as R
import glfw
CONTROL_INCREMENT = 0.01  # Amount to move joints per keypress

# from phantomtouch.overlay_robot import filter_trajectories, normal_up_to_quaternion

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Set up logging to output to console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


ROBOT_IP = "192.168.104.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
extrinsics = np.load("/home/ayad/ontouch/data/calibration/orbbec/robotbase_camera_transform_orbbec_fr4.npy")


def key_callback(window, key, scancode, action, mods):
    """
    GLFW key callback to interactively control joint positions.
    """
    if action != glfw.PRESS and action != glfw.REPEAT:
        return  # Ignore key releases

    # Define joint controls
    if key == glfw.KEY_D: 
        translation[0]+= CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_A:
        translation[0] -= CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_W:
        translation[1] += CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_S:
        translation[1] -= CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_Q:
        translation[2] += CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_Z:
        translation[2] -= CONTROL_INCREMENT
        robot.set_cartesian_position(
            rcsss.common.Pose(
                translation=translation,
                rotation=robot.get_cartesian_position().rotation_m(),
            )
        )
    elif key == glfw.KEY_T:
        grip = gripper.get_normalized_width()
        print(f"grip: {grip}")
        gripper.set_normalized_width(np.clip(grip + CONTROL_INCREMENT/0.15, 0, 1))
    elif key == glfw.KEY_R:
        grip = gripper.get_normalized_width()
        print(f"grip: {grip}")
        gripper.set_normalized_width(np.clip(grip - CONTROL_INCREMENT/0.15, 0, 1))
    # do the same for the rotation
    elif key == glfw.KEY_I:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector=np.add(rotation, [0, 0, CONTROL_INCREMENT])
        )
        robot.set_cartesian_position(rotation)
    elif key == glfw.KEY_K:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector= np.add(rotation , [0, 0, -CONTROL_INCREMENT])
        )
        print(rotation)
        robot.set_cartesian_position(rotation)
    elif key == glfw.KEY_J:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector=np.add(rotation,[0, CONTROL_INCREMENT, 0])
        )
        robot.set_cartesian_position(rotation)
    elif key == glfw.KEY_L:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector=np.add(rotation,[0, -CONTROL_INCREMENT, 0])
        )
        robot.set_cartesian_position(rotation)
    elif key == glfw.KEY_U:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector=np.add(rotation,[CONTROL_INCREMENT, 0, 0])
        )
        robot.set_cartesian_position(rotation)
    elif key == glfw.KEY_O:
        rotation = robot.get_cartesian_position().rotation_rpy().as_vector()
        rotation = rcsss.common.Pose(
            translation=translation,
            rpy_vector= np.add(rotation,[-CONTROL_INCREMENT, 0, 0]),
        )
        robot.set_cartesian_position(rotation)
    


def main():
    # Initialize GLFW
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    user, pw = load_creds_fr3_desk()
    logger.info("Initializing FCI...")
    resource_manger = FCI(
        Desk(ROBOT_IP, user, pw),
        unlock=False,
        lock_when_done=False,
        guiding_mode_when_done=False,
    )
    logger.info("Initialized FCI, Connecting to robot...")
    with resource_manger:
        global translation, robot, gripper
        logger.info("Connected to robot.")
        urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )  # get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robotics_library_tcp_offset = 0.15  # measured from flange to finger tip, automatically applied by the internal controller.
        robot_cfg.tcp_offset = rcsss.common.Pose(
            rcsss.common.FrankaHandTCPOffset()
        ) * rcsss.common.Pose(translation=[0, 0, robotics_library_tcp_offset])
        gripper_cfg = rcsss.hw.FHConfig()
        gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
        robot.set_parameters(robot_cfg)
        logger.info("Robot parameters set.")

        # get the current pose
        current_pose = robot.get_cartesian_position()
        translation = current_pose.translation()
        # Create GLFW window
        window = glfw.create_window(1200, 800, "robot interactive sandbox", None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("GLFW window creation failed")

        glfw.make_context_current(window)

        # Set up GLFW key callback
        glfw.set_key_callback(window, key_callback)
        while not glfw.window_should_close(window):
            # Swap buffers and poll events
            glfw.swap_buffers(window)
            glfw.poll_events()

    # Cleanup
    glfw.terminate()

if __name__ == "__main__":
    main()
