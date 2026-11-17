import logging
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import time

# Add parent directory to path to import clients
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))
from hardware.robot.franka_rpc_client import FrankaRPCClient, DEFAULT_ROBOT_URL

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Set up logging to output to console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


ROBOT_URL = DEFAULT_ROBOT_URL

def smooth_quaternions(quaternions, window_size=5):
    pad = window_size // 2
    padded = np.pad(quaternions, ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.zeros_like(quaternions)

    for i in range(len(quaternions)):
        window = padded[i:i+window_size]

        # Ensure continuity: flip quaternions to the same hemisphere
        for j in range(1, window.shape[0]):
            if np.dot(window[j], window[j - 1]) < 0:
                window[j] = -window[j]

        avg = np.mean(window, axis=0)
        avg /= np.linalg.norm(avg)
        smoothed[i] = avg

    return smoothed



def moving_average(data, window_size=5):
    pad_width = window_size // 2
    if data.ndim == 1:
        padded = np.pad(data, (pad_width,), mode="edge")
        kernel = np.ones(window_size) / window_size
        return np.convolve(padded, kernel, mode="valid")
    else:
        padded = np.pad(data, ((pad_width, pad_width), (0, 0)), mode="edge")
        kernel = np.ones(window_size) / window_size
        return np.array([
            np.convolve(padded[:, i], kernel, mode="valid")
            for i in range(data.shape[1])
        ]).T
    


def main():
    logger.info("Connecting to robot via RPC...")
    robot = FrankaRPCClient(ROBOT_URL)
    
    try:
        # Test connection
        current_pose = robot.call("get_pose_matrix")
        logger.info(f"Connected to robot. Current pose: {current_pose}")
        
        episodes = [
            "/home/epon04yc/example_5/dataset/e0/example_5_e0.npz"
        ]
        
        data = np.load(episodes[0])
        logger.info(f"Loaded episode with {len(data['action'])} frames")
        
        # Extract trajectory data
        positions = data["action"][:, :3]  # x, y, z
        # positions[:, 2] += 0.02  # Add offset to z for clearance
        positions[:,1] -=0.06
        rotations = data["action"][:, 3:6]  # roll, pitch, yaw
        grips = data["action"][:, 6]  # gripper width
        
        # Normalize grips to be between 0 and 1
        grips = (grips - np.min(grips)) / (np.max(grips) - np.min(grips))
        
        logger.info(f"Executing trajectory with {len(positions)} waypoints...")
        
        # Execute trajectory
        for i, (position, rotation, grip) in enumerate(zip(positions, rotations, grips)):
            logger.info(f"Waypoint {i+1}/{len(positions)}: pos={position}, rot={rotation}, grip={grip:.3f}")

            rotation = R.from_euler('xyz', rotation, degrees=False).as_matrix()

            # Set cartesian position (position + orientation as RPY)
            result = robot.call(
                "set_cartesian_position",
                {
                    "position": position.tolist(),
                    "orientation": rotation.tolist(),
                },
            )
            logger.info(f"set_cartesian_position result: {result}")
            if "error" in result.keys():
                result = robot.call("automatic_error_recovery")
                logger.info(f"automatic_error_recovery result: {result}")
                continue  # Skip to next waypoint
            # Set gripper width
            # if grip < 0.2:
            #     gripper_result = robot.call("set_gripper_width", 0)
            # elif grip > 0.8:
            #     gripper_result = robot.call("set_gripper_width", 1)
            # gripper_result = robot.call("set_gripper_width", 0)
            
            # Small delay between waypoints
            time.sleep(0.1)
            
            if i % 10 == 0:  # Log every 10 waypoints
                logger.info(f"Progress: {i}/{len(positions)} waypoints executed")
        
        logger.info("Trajectory execution complete!")
        
    except Exception as e:
        logger.error(f"Error during trajectory execution: {e}")
        raise
    finally:
        robot.close()
        logger.info("Connection closed.")

if __name__ == "__main__":
    main()
