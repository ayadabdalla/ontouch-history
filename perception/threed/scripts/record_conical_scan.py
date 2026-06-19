# Import standard libraries
import logging
import os
import sys
import numpy as np
import cv2
import json
from datetime import datetime

# Import repo modules
from hardware.robot.franka_rpc_client import FrankaRPCClient
from hardware.robot.robot import (
    ROBOT_IP,
    generate_step_orientation,
    generate_step_pos,
)
from core.transforms import rt2hom

# Import RealSense
try:
    import pyrealsense2 as rs
except ImportError:
    print("Error: pyrealsense2 not installed. Please install with: pip install pyrealsense2")
    sys.exit(1)

WORLD_to_ROBOTFOUR = rt2hom(np.eye(3), [0.4, 0, 0])

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

# constants
POSE_IN_WORLD = [0, 0, 0.12, 1]
user = "Abdullah"  # Consider using environment variables for credentials
pw = '"5MrZ_ve?CK>,L4'
repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scan_object = "utn_cup"

# RealSense configuration
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30
REALSENSE_SERIAL = None  # Set to specific serial number if needed, e.g., "123456789"

class RealSenseRecorder:
    """Class to handle RealSense D405 camera operations"""
    
    def __init__(self, width=REALSENSE_WIDTH, height=REALSENSE_HEIGHT, fps=REALSENSE_FPS, serial_number=REALSENSE_SERIAL):
        self.width = width
        self.height = height
        self.fps = fps
        self.serial_number = serial_number
        self.pipeline = None
        self.config = None
        self.align = None
        self.device_serial = None
        
    def initialize(self):
        """Initialize the RealSense pipeline"""
        try:
            # List available devices first
            ctx = rs.context()
            devices = ctx.query_devices()
            
            if len(devices) == 0:
                logger.error("No RealSense devices found")
                return False
            
            # Log available devices
            logger.info(f"Found {len(devices)} RealSense device(s):")
            for i, device in enumerate(devices):
                serial = device.get_info(rs.camera_info.serial_number)
                name = device.get_info(rs.camera_info.name)
                logger.info(f"  Device {i}: {name} (Serial: {serial})")
            
            # Create a pipeline
            self.pipeline = rs.pipeline()
            # Create a config and configure the pipeline
            self.config = rs.config()
            # Enable specific device by serial number if provided
            if self.serial_number:
                logger.info(f"Attempting to connect to device with serial: {self.serial_number}")
                self.config.enable_device(self.serial_number)
                self.device_serial = self.serial_number
            else:
                # Use the first available device and get its serial
                first_device = devices[0]
                logger.info("No serial specified, using the first available device.")
                self.device_serial = first_device.get_info(rs.camera_info.serial_number)
                logger.info(f"No serial specified, using first device: {self.device_serial}")
            
            # Enable depth and color streams
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            
            # Start streaming with the config
            profile = self.pipeline.start(self.config)
            
            # Get device info from the active profile
            device = profile.get_device()
            sensor = device.query_sensors()[0]  # Assuming the first sensor is the one we want
            sensor.set_option(rs.option.exposure, 33000)  # lower bound helps in some cases
            actual_serial = device.get_info(rs.camera_info.serial_number)
            device_name = device.get_info(rs.camera_info.name)
            firmware_version = device.get_info(rs.camera_info.firmware_version)
            
            logger.info(f"Connected to: {device_name}")
            logger.info(f"Serial Number: {actual_serial}")
            logger.info(f"Firmware Version: {firmware_version}")
            
            # Create an align object to align depth frames to color frames
            align_to = rs.stream.color
            self.align = rs.align(align_to)
            
            # Get camera intrinsics
            color_profile = profile.get_stream(rs.stream.color)
            depth_profile = profile.get_stream(rs.stream.depth)
            
            self.color_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
            self.depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
            
            logger.info("RealSense D405 initialized successfully")
            logger.info(f"Color intrinsics: {self.color_intrinsics}")
            
            # Warm up the camera
            for _ in range(50):
                self.pipeline.wait_for_frames()
                
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize RealSense: {e}")
            return False
    
    def capture_rgbd(self):
        """Capture aligned RGB and depth frames"""
        try:
            # Wait for a coherent pair of frames
            frames = self.pipeline.wait_for_frames()
            
            # Align the depth frame to color frame
            aligned_frames = self.align.process(frames)
            
            # Get aligned frames
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                logger.warning("Failed to get both color and depth frames")
                return None, None
            
            # Convert images to numpy arrays
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            
            return color_image, depth_image
            
        except Exception as e:
            logger.error(f"Failed to capture RGBD: {e}")
            return None, None
    
    def save_rgbd_data(self, color_image, depth_image, pose_info, save_dir, frame_id):
        """Save RGB, depth images and pose information"""
        try:
            # Create subdirectories if they don't exist
            rgb_dir = os.path.join(save_dir, "rgb")
            depth_dir = os.path.join(save_dir, "depth")
            os.makedirs(rgb_dir, exist_ok=True)
            os.makedirs(depth_dir, exist_ok=True)
            
            # Save RGB image
            rgb_filename = f"rgb_{frame_id:04d}.png"
            rgb_path = os.path.join(rgb_dir, rgb_filename)
            cv2.imwrite(rgb_path, color_image)
            
            # Save depth image (as 16-bit PNG to preserve depth precision)
            depth_filename = f"depth_{frame_id:04d}.png"
            depth_path = os.path.join(depth_dir, depth_filename)
            cv2.imwrite(depth_path, depth_image)
            
            # Save pose and camera info
            metadata = {
                "frame_id": frame_id,
                "timestamp": datetime.now().isoformat(),
                "pose_in_world": pose_info["pose_in_world"].tolist() if hasattr(pose_info["pose_in_world"], 'tolist') else pose_info["pose_in_world"],
                "orientation": pose_info["orientation"].tolist() if hasattr(pose_info["orientation"], 'tolist') else pose_info["orientation"],
                "pose_in_robot": pose_info["pose_in_robot"].tolist() if hasattr(pose_info["pose_in_robot"], 'tolist') else pose_info["pose_in_robot"],
                "robot_cartesian_pose": pose_info["robot_cartesian_pose"],
                "camera_intrinsics": {
                    "width": self.color_intrinsics.width,
                    "height": self.color_intrinsics.height,
                    "fx": self.color_intrinsics.fx,
                    "fy": self.color_intrinsics.fy,
                    "ppx": self.color_intrinsics.ppx,
                    "ppy": self.color_intrinsics.ppy,
                    "model": str(self.color_intrinsics.model),
                    "coeffs": self.color_intrinsics.coeffs
                },
                "camera_info": {
                    "serial_number": self.device_serial,
                    "device_type": "RealSense D405"
                },
                "rgb_filename": rgb_filename,
                "depth_filename": depth_filename
            }
            
            metadata_filename = f"metadata_{frame_id:04d}.json"
            metadata_path = os.path.join(save_dir, metadata_filename)
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Saved RGBD data for frame {frame_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save RGBD data: {e}")
            return False
    
    def close(self):
        """Close the RealSense pipeline"""
        if self.pipeline:
            self.pipeline.stop()
            logger.info("RealSense pipeline closed")

def create_output_directory():
    """Create output directory with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(repo_dir, scan_object, f"scan_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Created output directory: {output_dir}")
    return output_dir

if __name__ == "__main__":
    
    # Create output directory
    output_dir = create_output_directory()

    # Initialize RealSense camera
    robot = FrankaRPCClient("http://172.29.4.15:8000/RPC2")
    camera = RealSenseRecorder()
    if not camera.initialize():
        logger.error("Failed to initialize RealSense camera. Exiting.")
        sys.exit(1)

    try:
        start_pos = np.array(robot.call("get_pose_matrix")['pose_matrix'])[:3, 3]
        start_rot = np.array(robot.call("get_pose_matrix")['pose_matrix'])[:3, :3]


        logger.info(f"start_pos: {start_pos}")
        logger.info(f"start_rot: {start_rot}")

        # Generate trajectory
        orns = generate_step_orientation(
            roll=3.14, tilt_angle=np.pi / 4, angular_step=0.05
        )
        poses = generate_step_pos(
            POSE_IN_WORLD, r=0.08, pos_initial_angle=0, steps_nu=len(orns), disturbance_step=None
        )
        
        if len(poses) == len(orns) * 7:  # generated poses have controlled noise
            orns = np.repeat(orns, 7, axis=0)
        
        views_in_world = list(zip(poses, orns))
        total_poses = len(views_in_world)
        
        # Save scan configuration
        scan_config = {
            "total_poses": total_poses,
            "start_time": datetime.now().isoformat(),
            "robot_start_position": start_pos.tolist(),
            "robot_start_rotation": start_rot.tolist(),
            "world_to_robot_transform": WORLD_to_ROBOTFOUR.tolist(),
            "camera_config": {
                "width": camera.width,
                "height": camera.height,
                "fps": camera.fps,
                "serial_number": camera.device_serial
            }
        }
        
        config_path = os.path.join(output_dir, "scan_config.json")
        with open(config_path, 'w') as f:
            json.dump(scan_config, f, indent=2)

        # Execute trajectory with RGBD capture
        successful_captures = 0
        for j, (pose_in_world, orn) in enumerate(views_in_world):
            logger.info(f"Progress: {j+1}/{total_poses}")
            pose_in_robot = WORLD_to_ROBOTFOUR.dot(pose_in_world)
            try:
                # Move robot to target pose
                current_translation = np.array(robot.call("get_pose_matrix")['pose_matrix'])[:3, 3]
                current_rotation = np.array(robot.call("get_pose_matrix")['pose_matrix'])[:3, :3]

                if np.all(np.abs(robot.call("get_joint_velocity")["joint_velocity"]) < 0.01):
                    move_success=robot.call("set_cartesian_position", {
                        "position": pose_in_robot[:3].tolist(),
                        "orientation": orn[:3].tolist(),
                    })
                    print(move_success)
                else:
                    print("Robot is still moving, please wait for it to stop before sending new commands.")

                # Get current robot pose for verification
                current_pose_matrix = np.array(robot.call("get_pose_matrix")['pose_matrix'])
                
            except Exception as e:
                logger.error(f"Error at pose {j+1}: {e}")
                print("automatic error recovery",robot.call("automatic_error_recovery"))
                continue
            if  isinstance(move_success,dict) and "error" in move_success:
                logger.error(f"Failed to move robot to pose {j+1}: {move_success['error']}")
                continue

            # Capture RGBD data
            logger.info(f"Capturing RGBD data at pose {j+1}")
            color_image, depth_image = camera.capture_rgbd()
            if color_image is not None and depth_image is not None:
                # Prepare pose information
                pose_info = {
                    "pose_in_world": pose_in_world,
                    "orientation": orn,
                    "pose_in_robot": pose_in_robot,
                    "robot_cartesian_pose": {
                        "translation": current_pose_matrix[:3, 3].tolist(),
                        "rotation_matrix": current_pose_matrix[:3, :3].tolist()
                    }
                }
                
                # Save RGBD data
                if camera.save_rgbd_data(color_image, depth_image, pose_info, output_dir, j):
                    successful_captures += 1
                else:
                    logger.warning(f"Failed to save RGBD data for pose {j+1}")
            else:
                logger.warning(f"Failed to capture RGBD data at pose {j+1}")
            print("position in robot",pose_in_robot)
            print("orientation in robot", orn)

        # Save final statistics
        final_stats = {
            "end_time": datetime.now().isoformat(),
            "total_poses_attempted": total_poses,
            "successful_captures": successful_captures,
            "success_rate": successful_captures / total_poses if total_poses > 0 else 0
        }
        
        stats_path = os.path.join(output_dir, "scan_statistics.json")
        with open(stats_path, 'w') as f:
            json.dump(final_stats, f, indent=2)
        
        logger.info(f"Scan completed! Successfully captured {successful_captures}/{total_poses} poses")
        logger.info(f"Data saved to: {output_dir}")

    except Exception as e:
        logger.error(f"Critical error during execution: {e}")
    finally:
        # Always close the camera
        camera.close()
        logger.info("Done!")

# Note: All RealSense functions that are deprecated or no longer available in the latest RealSense SDK have been removed or replaced with their current equivalents.
# Only supported RealSense API calls are retained in this script.