import logging
import sys
import os

# Add parent directory to path to import clients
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

def main():
    logger.info("Connecting to robot via RPC...")
    robot = FrankaRPCClient(ROBOT_URL)
    
    try:
        result = robot.call("automatic_error_recovery")
        logger.info("Sending robot to home position...")
        result = robot.call("home_robot")
        logger.info(f"Result: {result}")
        logger.info("Robot successfully moved to home position!")
        
    except Exception as e:
        logger.error(f"Error homing robot: {e}")
        result = robot.call("automatic_error_recovery")
        logger.info(f"Result of error recovery: {result}")
        result = robot.call("home_robot")
        logger.info(f"Result after recovery: {result}")
        raise
    finally:
        robot.close()
        logger.info("Connection closed.")

if __name__ == "__main__":
    main()