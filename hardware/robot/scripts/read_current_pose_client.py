"""
Read current robot pose using RPC client.
This script connects to the robot control server via RPC instead of direct connection.
"""
import sys
import os
import xmlrpc.client
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from hardware.robot.franka_rpc_client import FrankaRPCClient, DEFAULT_ROBOT_URL

def main():
    # Create RPC client - adjust the IP address to match your server
    server_url = DEFAULT_ROBOT_URL  # set ONTOUCH_ROBOT_URL to override
    
    print(f"Connecting to robot server at {server_url}")
    robot = FrankaRPCClient(server_url)
    
    try:
        # Get the current pose
        print("\n=== Reading Current Robot Pose ===")
        
        # Get pose matrix
        pose_matrix = robot.call("get_pose_matrix")
        print("\nPose Matrix:")
        if isinstance(pose_matrix, dict) and "pose_matrix" in pose_matrix:
            matrix = pose_matrix["pose_matrix"]
            for row in matrix:
                print(f"  {row}")
        else:
            print(pose_matrix)
        
        # Get cartesian position if available
        try:
            cartesian_pos = robot.call("get_cartesian_position")
            print("\nCartesian Position:")
            print(cartesian_pos)
        except Exception as e:
            print(f"Note: get_cartesian_position not available - {e}")
        
        # Get joint position if available
        try:
            joint_pos = robot.call("get_joint_position")
            print("\nJoint Position:")
            print(joint_pos)
        except Exception as e:
            print(f"Note: get_joint_position not available - {e}")
            
    except xmlrpc.client.Fault as err:
        print(f"RPC Fault occurred: {err.faultCode} {err.faultString}")
    except xmlrpc.client.ProtocolError as err:
        print(f"Protocol error: {err.url} {err.errcode} {err.errmsg}")
    except ConnectionRefusedError:
        print(f"Error: Could not connect to server at {server_url}")
        print("Make sure the robot control server is running.")
    except Exception as e:
        print(f"Error: {e}")
        robot.close()
        print("\nConnection closed.")

if __name__ == "__main__":
    import xmlrpc.client
    main()
