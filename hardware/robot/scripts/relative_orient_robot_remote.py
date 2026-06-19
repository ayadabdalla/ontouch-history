from hardware.robot.franka_rpc_client import FrankaRPCClient
import numpy as np
from scipy.spatial.transform import Rotation as R

CONTROL_INCREMENT = 0.1  # Amount to move joints per keypress
robot = FrankaRPCClient("http://172.29.4.15:8000/RPC2")

# wait for a key press
while True:
    current_pose = np.array(robot.call("get_pose_matrix")['pose_matrix'])
    current_translation = current_pose[:3,3].tolist()
    rotation = current_pose[:3, :3]
    current_rotation = R.from_matrix(rotation).as_euler('xyz', degrees=False)
    key = input("Press 'a' to rotate left, 'd' to rotate right, 'w' to move up, 's' to move down, 'q' to quit: ")
    if key == 'q':
        break
    elif key == 'a':
        current_rotation = np.add(current_rotation, [0, CONTROL_INCREMENT, 0])
    elif key == 'd':
        current_rotation = np.add(current_rotation, [-CONTROL_INCREMENT, 0, 0])

    print(robot.call("set_cartesian_position", {
        "position": current_translation,
        "orientation": current_rotation.tolist()
    }))