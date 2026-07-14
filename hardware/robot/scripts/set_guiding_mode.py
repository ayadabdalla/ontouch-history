import logging
import sys
import os
import argparse

# Add parent directory to path to import clients
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))
from hardware.robot.franka_rpc_client import FrankaRPCClient

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Set up logging to output to console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

ROBOT_URL = "http://10.42.0.175:9000/RPC2"
# ROBOT_URL = "http://172.17.0.1:9002/RPC2"

def main():
    parser = argparse.ArgumentParser(description="Enable or disable robot guiding mode")
    parser.add_argument(
        "mode",
        type=str,
        choices=["on", "off", "enable", "disable", "true", "false", "1", "0"],
        help="Guiding mode state: on/enable/true/1 to enable, off/disable/false/0 to disable"
    )
    args = parser.parse_args()
    
    # Parse the mode argument
    enable_modes = ["on", "enable", "true", "1"]
    enable = args.mode.lower() in enable_modes
    
    logger.info("Connecting to robot via RPC...")
    robot = FrankaRPCClient(ROBOT_URL)
    
    try:
        mode_str = "ENABLED" if enable else "DISABLED"
        logger.info(f"Setting guiding mode to {mode_str} (value: {enable})...")
        
        # Explicitly convert to boolean to ensure proper XML-RPC serialization
        result = robot.call("set_guiding_mode", bool(enable))
        
        logger.info(f"Result: {result}")
        logger.info(f"Guiding mode successfully {mode_str}!")
        
        if enable:
            logger.info("You can now manually guide the robot by hand.")
        else:
            logger.info("Robot is now locked for programmatic control.")
        
    except Exception as e:
        logger.error(f"Error setting guiding mode: {e}")
        raise
    finally:
        robot.close()
        logger.info("Connection closed.")

if __name__ == "__main__":
    main()
