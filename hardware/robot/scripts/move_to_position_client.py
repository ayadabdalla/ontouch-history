"""
Move robot to a specific translation while maintaining current orientation using RPC client.
This script connects to the robot control server via RPC instead of direct connection.
"""
import sys
import os
import xmlrpc.client
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from hardware.robot.franka_rpc_client import FrankaRPCClient, DEFAULT_ROBOT_URL

def main():
    # Create RPC client - adjust the IP address to match your server
    server_url = DEFAULT_ROBOT_URL
    
    print(f"Connecting to robot server at {server_url}")
    robot = FrankaRPCClient(server_url)
    
    try:
        # Get the current pose to extract orientation
        print("\n=== Reading Current Robot Orientation ===")
        current_pose = robot.call("get_cartesian_position")
        
        if "error" in current_pose:
            print(f"Error getting current pose: {current_pose['error']}")
            return
        
        current_position = current_pose.get('position')
        current_orientation_matrix = current_pose.get('orientation')  # This is a rotation matrix (3x3)
        
        # Convert rotation matrix to RPY (roll, pitch, yaw) as required by set_cartesian_position
        rotation_matrix = np.array(current_orientation_matrix)
        rotation_obj = R.from_matrix(rotation_matrix)
        current_orientation_rpy = rotation_obj.as_euler('xyz', degrees=False).tolist()  # [roll, pitch, yaw] in radians
        
        print(f"Current Position: {current_position}")
        print(f"Current Orientation (Rotation Matrix):")
        for row in current_orientation_matrix:
            print(f"  {row}")
        print(f"Current Orientation (RPY in radians): {current_orientation_rpy}")
        
        # Define target position (modify these values as needed)
        # Example: move to position [0.5, 0.0, 0.3]
        target_position = [0.4, 0.0, 0.3]
        
        print(f"\n=== Moving to Target Position ===")
        print(f"Target Position: {target_position}")
        print(f"Keeping Orientation (RPY): {current_orientation_rpy}")
        
        # Prepare the target pose with new position and current orientation
        # IMPORTANT: set_cartesian_position expects 'orientation' as RPY vector, not rotation matrix
        target_pose = {
            'position': target_position,
            'orientation': rotation_matrix.tolist()  # Must be RPY [roll, pitch, yaw] in radians
        }
        
        # Move the robot
        result = robot.call("set_cartesian_position", target_pose)
        
        if result is None:
            print("\n✓ Robot moved successfully!")
        elif "error" in result:
            print(f"\n✗ Error moving robot: {result['error']}")
        else:
            print(f"\nResult: {result}")
        
        # Verify final position
        print("\n=== Verifying Final Position ===")
        final_pose = robot.call("get_cartesian_position")
        if "error" not in final_pose:
            final_position = final_pose.get('position')
            final_orientation_matrix = final_pose.get('orientation')
            final_rotation = R.from_matrix(np.array(final_orientation_matrix))
            final_orientation_rpy = final_rotation.as_euler('xyz', degrees=False).tolist()
            
            print(f"Final Position: {final_position}")
            print(f"Final Orientation (RPY in radians): {final_orientation_rpy}")
        
    except xmlrpc.client.Fault as err:
        print(f"RPC Fault occurred: {err.faultCode} {err.faultString}")
    except xmlrpc.client.ProtocolError as err:
        print(f"Protocol error: {err.url} {err.errcode} {err.errmsg}")
    except ConnectionRefusedError:
        print(f"Error: Could not connect to server at {server_url}")
        print("Make sure the robot control server is running.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        robot.close()
        print("\nConnection closed.")

if __name__ == "__main__":
    print("=" * 60)
    print("Robot Motion Control - Move to Specific Position")
    print("=" * 60)
    print("\nWARNING: This script will move the robot!")
    print("Make sure the workspace is clear and safe.")
    
    # Optional: Add a confirmation prompt
    user_input = input("\nProceed with robot motion? (yes/no): ").strip().lower()
    if user_input in ['yes', 'y']:
        main()
    else:
        print("Motion cancelled by user.")
