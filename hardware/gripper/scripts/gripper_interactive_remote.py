from hardware.robot.franka_rpc_client import FrankaRPCClient
import sys
import termios
import tty

robot = FrankaRPCClient()  # endpoint from ONTOUCH_ROBOT_URL

def getch():
    """Get a single character from stdin without pressing Enter."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        char = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return char
# robot.call('set_gripper_width', 0.26)  # Close the gripper initially
robot.call('set_gripper_width', 1)
try:
    gripper_width = robot.call('get_gripper_width')['gripper_width']
    print(gripper_width)
    # gripper_width = gripper_width['gripper_width']  # Get initial gripper width
except Exception as e:
    print(f"exception:{gripper_width['error']}")
    gripper_width = 1  # Default value if key is not found
increment = 0.2  # Increment value

print("Press '+' to increase gripper width, '-' to decrease, and 'q' to quit.")
print("Press any key to start...")

while True:
    char = getch()
    
    if char == '+':
        gripper_width += increment
        try:
            robot.call('set_gripper_width', float(gripper_width))
            print(f"Gripper width increased to: {gripper_width:.3f}")
        except Exception as e:
            print(f"Error setting gripper width: {e}")
        
    elif char == '-':
        gripper_width = max(0.0, gripper_width - increment)  # Ensure width doesn't go below 0
        try:
            robot.call('set_gripper_width', float(gripper_width))
            print(f"Gripper width decreased to: {gripper_width:.3f}")
        except Exception as e:
            print(f"Error setting gripper width: {e}")
        
    elif char == 'q':
        print("Exiting...")
        break

    elif char == 'g':
        robot.call('set_guiding_mode', True)
        print("Guiding mode enabled.")
        
    elif char == 'h':
        robot.call('set_guiding_mode', False)
        print("Guiding mode disabled.")
        
    elif char == '\x03':  # Ctrl+C
        print("\nExiting...")
        break