import logging
import sys
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path
from scipy.spatial.transform import Rotation as R  # Import the Rotation class from scipy

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

ROBOT_IP = "192.168.104.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE

def main():
    user = 'Abdullah'
    pw ='"5MrZ_ve?CK>,L4'
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=False, lock_when_done=False, guiding_mode_when_done=False)
    with resource_manger:
        urdf_path = get_urdf_path(urdf_path=None, allow_none_if_not_found=False) #get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset()) * rcsss.common.Pose(translation=[0, 0, 0])  
        robot.set_parameters(robot_cfg)      
        print(robot.get_cartesian_position(),"current pose")
        print(robot.get_joint_position(),"joint position")
        print(robot.get_cartesian_position().rotation_q())
        # print(robot.get_state())

if __name__ == "__main__":
    main()