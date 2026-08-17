# python dependencies
import os
import queue
import signal
import sys
import threading
import zipfile
from anyio import Path
import cv2
import numpy as np
from numpy.lib import format as npy_format
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
import time
from typing import List, Optional, Dict, Tuple
import open3d as o3d
import json
import torch

# repository dependencies
from perception.feature_matching.roma_session import RoMaSession
from perception.feature_matching.roma_utils import (
    pick_reference_indices_on_image_from_camera,
    render_geometry_from_camera,
    roma_launch_clicks_and_run,
    roma_push_matches_to_tracker,
    roma_set_image_from_active,
    roma_set_image_from_image,
    roma_show_window,
)
from perception.feature_matching.cotracker_session import CoTrackerSession
from hardware.robot.franka_rpc_client import FrankaRPCClient
from hardware.cameras.realsense import RealSenseCamera
from hardware.cameras.orbbec import OrbbecCamera
from perception.threed.rgbd_object_pose_estimator import RGBDObjectPoseEstimator
from perception.threed.o3d_utils import ContinuousO3DViewer
from core.pointcloud import make_o3d_intrinsics
from perception.threed.o3d_utils import pick_reference_indices

# SAM3DPoseEstimator is conditionally imported when enable_sam3d is True

# device libraries
from touch.base import TactileSensorInterface
from touch.real.digit import DigitSensor
from touch.real.digit_zmq_client import RemoteDigitSensor

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.NullHandler())


class RobotInteractiveController:
    """
    Interactive robot controller with camera visualization, optional recording, and SAM2 segmentation.
    Uses OpenCV for display - works well over SSH X forwarding.

    Features:
    - Real-time camera feed with depth sensing (Orbbec + dual RealSense)
    - Interactive robot control via keyboard and mouse
    - Optional data recording for later analysis
    - Dual digit sensor integration
    - Multi-camera support with synchronized display
    - SAM2 object segmentation with point prompts
    """

    def __init__(
        self,
        cfg: OmegaConf,
    ):
        """
        Initialize the robot controller.

        Args:
            cfg: Preloaded OmegaConf configuration object
        """
        self.cfg = cfg

        # Feature toggles
        self.pose_estimator = self.cfg.get("pose_estimator", "icp")
        self.enable_3D_pose_tracker = self.cfg.get("enable_3D_pose_tracker", False)
        self.enable_sam3d = self.cfg.get("enable_sam3d", False)
        self.enable_recording = self.cfg.get("enable_recording", False)
        self.enable_realsense = self.cfg.get("enable_realsense", False)
        self.enable_orbbec = self.cfg.get("enable_orbbec", False)
        self.enable_sam2 = self.cfg.get("enable_sam2", False)
        self.enable_force_controller = self.cfg.get("enable_force_controller", False)
        self.enable_reconstruction_viewer = self.cfg.get("enable_reconstruction_viewer", False)

        # Set once the first Ctrl+C starts cleanup — a second Ctrl+C while
        # save_recordings() is mid-write must not call sys.exit() again, or
        # it truncates the .npz file that's currently being written.
        self._shutting_down = False

        # Devices configurations
        self.robot_url = self.cfg.robot_url
        self.digit_serials: Dict[str, str] = dict(self.cfg.DIGIT_SERIALS)
        self.camera_extrinsics: Dict[str, np.ndarray] = {}

        # Algorithms and models
        ## SAM2 segmentation
        self.sam2_model_cfg = self.cfg.sam2_cfg.model_cfg
        self.sam2_checkpoint = self.cfg.sam2_cfg.checkpoint
        self.sam2_segmentators: Dict[str, SAM2Segmentator] = {}
        self.sam2_streaming_started: Dict[str, bool] = {}
        self.segmentation_mode: bool = False
        self.show_segmentation: bool = False
        self.sam2_prompt_points: Dict[str, List[Tuple[int, int]]] = {}
        self.masks: Dict[str, np.ndarray] = {}
        self.mask_centroid: Optional[Tuple[int, int]] = None
        self._seg_overlay: Optional[np.ndarray] = None
        ## SAM3D reconstruction
        self.sam3d_reconstructors: Dict[str, object] = {}
        self.current_sam3d_outputs = {}
        ## Force controller
        self._force_queue = queue.Queue()
        self._force_thread = None
        self._force_running = False
        self.force_controller = None
        self.force_mode = False
        self.force_windows_cleared = False
        # Set to interrupt SparshForceController.run() on its background
        # thread; must be cleared before the next 'f' press starts a new run.
        self._force_stop_event = threading.Event()
        self.force_start_frame_idx = None
        ## 3D pose tracker
        self.gt_mesh_path = self.cfg.gt_mesh_path
        self.pose_reconstructors: Dict[str, RGBDObjectPoseEstimator] = {}
        self.threed_object: List[Dict[str, np.ndarray]] = []
        self.target_ref_indices: Optional[np.ndarray] = None
        ## CoTracker session
        self.cotracker_device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.cotracker_key_window = "Click points (ENTER=start, BACKSPACE=undo)"
        self.cotracker_checkpoint: str | None = None
        self.cotracker: CoTrackerSession | None = None
        self.co_tracker_tracking_mode: bool = False
        self.display_image_tracker: Optional[np.ndarray] = None
        self.co_tracker_tracker_active: bool = False
        self.object_observation_keypoints: List[List[Tuple[int, int]]] = []
        ## RoMa session for A/B matching
        self.roma: RoMaSession | None = None
        self.roma_imgA_src: Optional[str] = None
        self.roma_imgB_src: Optional[str] = None
        self.roma_queries_px: Optional[List[Tuple[int, int]]] = None
        self.roma_certainty_thresh: float = 0.3
        self.roma_window_title: str = "RoMa A|B Matches (q/ESC to close)"
        self.roma_viz: Optional[np.ndarray] = None

        # Devices
        self.robot: Optional[FrankaRPCClient] = None
        self.digit_sensors: Dict[str, TactileSensorInterface] = {}
        self.realsense_cameras: Dict[str, RealSenseCamera] = {}
        self.orbbec_camera: Optional[OrbbecCamera] = None

        # State variables
        self.current_frame_idx = 0
        self.current_depth_data: Optional[np.ndarray] = None
        self.running: bool = False
        self.current_color_image: Optional[np.ndarray] = None
        self.active_camera: str = "orbbec"

        # Camera images
        self.camera_images: Dict[str, np.ndarray] = {}
        self.camera_depth_data: Dict[str, np.ndarray] = {}
        self.camera_depth_data_scale: Dict[str, float] = {}
        self.current_frame_poses: Dict[str, Tuple] = {}
        self.camera_frame_timestamps: Dict[str, float] = {}  # Track when each camera got new frame

        # Visualization windows
        self.main_window = "Robot Interactive Controller"
        self.depth_window = "Depth View"
        self.segmentation_window = "Segmentation View"
        self.orbbec_window = "Orbbec Camera"
        self.realsense_windows = {
            "rs_D435": "RealSense Camera 1",
            "rs_D405": "RealSense Camera 2",
        }

        # Recording data
        self.recordings = (
            {
                "threed_object": [],
                "timestamps": [],
                "robot_poses": [],
                "robot_joint_states": [],
                "gripper_widths": [],
                "digit_right_frames": [],
                "digit_left_frames": [],
                "orbbec_color_images": [],
                "orbbec_depth_data": [],
                "rsD435_color_images": [],
                "rsD405_color_images": [],
                "rsD435_depth_data": [],
                "rsD405_depth_data": [],
                "rsD435_depth_scale": [],
                "rsD405_depth_scale": [],
                "active_camera": [],
                "segmentation_masks": [],
                "segmentation_points": [],
                "metadata": {},
            }
            if self.enable_recording
            else None
        )

        # Control instructions overlay
        self.instructions = [
            "Controls:",
            "W A S D / Q Z - Move X/Y/Z axes",
            "I J K L / U O - Rotate around axes",
            "T/R - Open/Close gripper",
            "B/N - Gripper open/close commands",
            "G/H - Enable/Disable guiding mode",
            "1/2/3 - Switch active camera (Orbbec/RS1/RS2)",
            "ESC - Home robot",
            "Mouse click - Move to clicked point/ Segment object",
            "V - Toggle segmentation mode",
            "X - Toggle segmentation overlay",
            "Press 'e' to quit",
        ]
        # --- in __init__ after self.instructions definition ---
        self.default_control_increment = float(self.cfg.CONTROL_INCREMENT)
        self.default_rotation_increment = float(self.cfg.ROTATION_INCREMENT)
        self.default_gripper_increment = float(self.cfg.GRIPPER_INCREMENT)

        # Add hotkey help to the overlay
        self.instructions += [
            "",
            "Step size hotkeys:",
            "[ / ] - Pos step − / +",
            "' / ; - Rot step − / +",
            ", / . - Grip step − / +",
            "0 - Reset steps to defaults",
        ]

        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)

    def initialize(self, sparsh_cfg) -> bool:
        """
        Initialize all components of the system.

        Returns:
            True if initialization successful, False otherwise
        """
        try:
            # Initialize robot connection
            print("Connecting to robot...")
            self.robot = FrankaRPCClient(self.robot_url)

            # Initialize cameras
            self._load_camera_extrinsics()
            if self.enable_orbbec:
                print("Setting up Orbbec camera pipeline...")
                while True:
                    try:
                        self.orbbec_camera = OrbbecCamera()
                        self.orbbec_camera.initialize_stream(enable_sync=True)
                        break
                    except Exception as e:
                        print(f"Error setting up Orbbec camera pipeline: {e}")
                        continue
            if self.enable_realsense:
                print("Initializing RealSense cameras...")
                for name, serial in self.cfg.REALSENSE_SERIALS.items():
                    try:
                        rs_camera = RealSenseCamera()
                        rs_camera.initialize_stream(serial, self.cfg.realsense_cfg)
                        self.realsense_cameras[name] = rs_camera
                        print(
                            f"RealSense camera {name} ({serial}) initialized successfully"
                        )
                        # get camera intrinsics
                        intrinsics = rs_camera.get_intrinsics()
                        print(f"Intrinsics for {name}: {intrinsics}")
                        self.cfg.CAMERA_INTRINSICS[name] = {
                            "fx": intrinsics["fx"],
                            "fy": intrinsics["fy"],
                            "cx": intrinsics["ppx"],
                            "cy": intrinsics["ppy"],
                        }

                    except Exception as e:
                        print(
                            f"Warning: Failed to initialize RealSense camera {name} ({serial}): {e}"
                        )

            # Initialize digit sensors (local USB or remote RPC)
            sensor_host: Optional[str] = self.cfg.get("sensor_host", None)
            sensor_port: int = self.cfg.get("sensor_port", 9100)
            # digit_intensity_rgb = (0, 15, 15)
            if sensor_host:
                print(
                    f"Initializing digit sensors via RPC server at "
                    f"{sensor_host}:{sensor_port} ..."
                )
            else:
                print("Initializing digit sensors (local USB)...")
            for side, serial in self.digit_serials.items():
                try:
                    if sensor_host:
                        digit: TactileSensorInterface = RemoteDigitSensor(
                            host=sensor_host,
                            port=sensor_port,
                        )
                    else:
                        # digit = DigitSensor(serial, name=f"digit_{side}", intensity_rgb=digit_intensity_rgb)
                        digit = DigitSensor(serial, name=f"digit_{side}")
                    digit.connect()
                    # digit.set_intensity_rgb(*digit_intensity_rgb)
                    self.digit_sensors[side] = digit
                    print(f"Digit sensor {side} ({serial}) connected successfully")

                    intensity = self.cfg.get("DIGIT_INTENSITY", None)
                    if intensity is not None:
                        try:
                            digit.set_intensity_rgb(
                                intensity.r, intensity.g, intensity.b
                            )
                            print(
                                f"Set digit_{side} intensity to "
                                f"({intensity.r}, {intensity.g}, {intensity.b})"
                            )
                        except Exception as e:
                            print(f"Warning: Failed to set intensity for digit_{side}: {e}")
                except Exception as e:
                    print(f"Warning: Failed to initialize digit sensor {serial}: {e}")

            # Initialize sam2 models
            if self.enable_sam2:
                from perception.segmentation.sam2 import SAM2Segmentator
                cam_list = []
                if self.enable_orbbec:
                    cam_list.append("orbbec")
                if self.enable_realsense:
                    cam_list.extend(self.realsense_cameras.keys())

                for cam in cam_list:
                    seg = SAM2Segmentator(
                        model_cfg=self.sam2_model_cfg,
                        checkpoint_path=self.sam2_checkpoint,
                    )
                    self.sam2_segmentators[cam] = seg
                    print(f"SAM2 segmentation initialized for camera: {cam}")

            # Initialize visualization windows
            print("Initializing display windows...")
            self._initialize_opencv_windows()
            if self.enable_reconstruction_viewer:
                self.viewer = ContinuousO3DViewer()
            else:
                self.viewer = None

            # Initialize 3D pose trackers
            if self.enable_3D_pose_tracker:
                print("Initializing 3D pose trackers for all cameras...")
                # Get list of all cameras
                cam_list = []
                if self.enable_orbbec:
                    cam_list.append("orbbec")
                if self.enable_realsense:
                    cam_list.extend(self.realsense_cameras.keys())
                # Create a pose reconstructor for each camera
                for cam in cam_list:
                    # Load a separate CAD model instance for each camera to avoid shared state issues
                    gt_mesh = o3d.io.read_triangle_mesh(self.gt_mesh_path)
                    vertices = np.asarray(gt_mesh.vertices)
                    vertices /= 1000.0  # TODO:: hardcoded, asuming mm, Convert from mm to meters
                    # vertices *= 0.2     # Scale down to 20% of original size
                    gt_mesh.vertices = o3d.utility.Vector3dVector(vertices)
                    gt_mesh.compute_vertex_normals()
                    
                    # Build Open3D intrinsics for this camera
                    cam_int = self.cfg.CAMERA_INTRINSICS[cam]
                    width, height = self.cfg.CAMERA_RESOLUTIONS[cam]
                    intrinsics = make_o3d_intrinsics(
                        cam_int["fx"],
                        cam_int["fy"],
                        cam_int["cx"],
                        cam_int["cy"],
                        width,
                        height,
                    )
                    # Get the camera-to-robot transformation
                    cam2robot = self.camera_extrinsics[cam]
                    # Instantiate the pose tracker for this camera
                    # Only the first camera gets the viewer to avoid multiple viewer instances
                    self.pose_reconstructors[cam] = RGBDObjectPoseEstimator(
                        intrinsics,
                        cam2robot,
                        gt_geom=gt_mesh,
                        viewer=self.viewer if cam == cam_list[0] else None,
                    )
                    print(f"Pose tracker initialized for camera: {cam}")
                
                print(f"Initialized {len(self.pose_reconstructors)} pose trackers successfully")

            # Initialize force controller
            from touch.force.sparsh.digit_force_controller import (
                demo,
            )  # Initialize sparsh-based force controller

            if self.enable_force_controller:
                self.force_controller = demo(
                    sparsh_cfg,
                    self.robot,
                    list(self.digit_sensors.values()),
                    self.cfg.force_controller_parameters,
                    run_model=False,
                    stop_event=self._force_stop_event,
                    # run() executes on self._force_thread — a blocking
                    # input() prompt there never reaches the user and hangs
                    # the thread forever, so auto-return on stabilization.
                    interactive=False,
                )

            self.cotracker = CoTrackerSession(
                checkpoint=self.cotracker_checkpoint,
                device=self.cotracker_device,
                step=self.cfg.cotracker_cfg.step,
                click_window_title=self.cotracker_key_window,
            )

            # Initialize RoMa (for static A/B matching)
            self.roma = RoMaSession(
            device=(
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu"
                ),
                coarse_res=560,
                upsample_W=1152,
                upsample_H=864,
                certainty_threshold=self.roma_certainty_thresh,
                click_window_title_A="RoMa: Click points in A (Enter=done, q/Esc=cancel)",
            )

            # Initialize SAM3D reconstructors
            if self.enable_sam3d:
                from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
                for cam in cam_list:
                    cam_int = self.cfg.CAMERA_INTRINSICS[cam]
                    width, height = self.cfg.CAMERA_RESOLUTIONS[cam]
                    intrinsics = make_o3d_intrinsics(
                        cam_int["fx"],
                        cam_int["fy"],
                        cam_int["cx"],
                        cam_int["cy"],
                        width,
                        height,
                    )
                    if cam == "rs_D405":
                        self.sam3d_reconstructors[cam] = SAM3DPoseEstimator(
                            pipeline_cfg_path=self.cfg.sam3_cfg.sam3d_pipeline_cfg,
                            camera_name=cam,
                            T_robot_camera=self.camera_extrinsics[cam],
                            compile=False,
                            intrinsics=intrinsics,
                        )
                        print(f"SAM3D reconstructor initialized for camera: {cam}")
                        print(f"  intrinsics: fx={cam_int['fx']}, fy={cam_int['fy']}, cx={cam_int['cx']}, cy={cam_int['cy']}, w={width}, h={height}")
                        print(f"  extrinsics: {self.camera_extrinsics[cam]}")
                        break
            print("Initialization complete!")
            return True

        except Exception as e:
            print(f"Initialization failed: {e}")
            return False

    def _load_camera_extrinsics(self):
        """Load camera extrinsics matrices from files."""
        # Load RealSense extrinsics
        for camera_name, path in self.cfg.CAMERA_EXTRINSICS_PATHS.items():
            try:
                if os.path.exists(path):
                    extrinsics = np.load(path)
                    self.camera_extrinsics[camera_name] = extrinsics
                    print(f"Loaded extrinsics for {camera_name}")
                    print(extrinsics)
                else:
                    print(
                        f"Warning: Extrinsics file not found for {camera_name}: {path}"
                    )
                    # Use identity matrix as fallback
                    self.camera_extrinsics[camera_name] = np.eye(4)
            except Exception as e:
                print(f"Error loading extrinsics for {camera_name}: {e}")
                self.camera_extrinsics[camera_name] = np.eye(4)

    def run(self, sparsh_cfg):
        """
        Main execution loop.
        """
        # initialize() and the main loop both live inside this try/finally —
        # initialize() alone can connect the robot/cameras/digit sensors and
        # spawn the Sparsh worker process (e.g. via the force controller's
        # background-template pass) before failing on some later, unrelated
        # step, or being interrupted by Ctrl+C before the loop ever starts.
        # Without cleanup() covering that window too, those resources (the
        # worker process and its semaphores in particular) leak even though
        # force mode was never entered.
        try:
            if not self.initialize(sparsh_cfg):
                print("Failed to initialize system")
                return

            self.running = True
            print("Starting main loop...")
            self._print_instructions()

            while self.running:
                # FORCE MODE: block normal loop while force is running
                if self.force_mode:

                    if not self.force_windows_cleared:
                        cv2.destroyAllWindows()
                        cv2.namedWindow("Force Controller Camera", cv2.WINDOW_NORMAL)
                        cv2.resizeWindow("Force Controller Camera", 640, 480)
                        self.force_windows_cleared = True
                        print("[Force Mode] Showing only the force controller camera window.")

                    try:
                        cam = (
                            "rs_D435" if "rs_D435" in self.camera_images else
                            "orbbec"  if "orbbec"  in self.camera_images else
                            "rs_D405" if "rs_D405" in self.camera_images else
                            None
                        )
                        if cam is not None:
                            # _process_all_frames() is what normally refreshes
                            # camera_images, but it's skipped while force_mode is
                            # True — pull a fresh frame for just the displayed
                            # camera here so this window doesn't stay frozen.
                            if cam == "orbbec":
                                fresh, _, _ = self.orbbec_camera.get_aligned_rgbd()
                            else:
                                fresh, _, _ = self.realsense_cameras[cam].get_aligned_rgbd()
                            if fresh is not None:
                                self.camera_images[cam] = fresh

                            img = self.camera_images[cam]
                            if cam.startswith("rs"):
                                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                            cv2.imshow("Force Controller Camera", img)
                    except Exception:
                        pass

                    if self.enable_recording:
                        self._record_frame()

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('s'):     # <-- Stop force controller hotkey
                        print("Stopping force controller and returning to main UI...")
                        self._force_stop_event.set()
                        if self._force_thread is not None:
                            self._force_thread.join(timeout=5.0)
                            if self._force_thread.is_alive():
                                print("Warning: force controller thread did not stop within timeout")
                            else:
                                self._force_thread = None
                        self._force_stop_event.clear()

                        self.force_mode = False
                        self.force_windows_cleared = False

                        # Clear any pending messages from force thread
                        self._force_queue = queue.Queue()

                        # Re-open the main UI windows
                        self._initialize_opencv_windows()
                        continue

                    if not self._force_queue.empty():
                        _ = self._force_queue.get()
                        print("*** Force controller finished ***")

                        if self._force_thread is not None:
                            self._force_thread.join(timeout=2.0)
                            self._force_thread = None

                        self.force_mode = False
                        self.force_windows_cleared = False

                        print("[Force Mode] Restoring UI windows...")
                        self._initialize_opencv_windows()
                        continue

                    # IMPORTANT: Save CPU
                    time.sleep(0.01)
                    continue
                try:
                    self._process_all_frames()
                except Exception as e:
                    print(f"Error processing frames: {e}")

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key != 255:  # A key was pressed
                    if not self._handle_keyboard_input(key):
                        break

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self.cleanup()

    def _process_all_frames(self):
        """Process frames from all active cameras."""
        # Process Orbbec camera
        if self.enable_orbbec:
            color_image, depth_data, orbbec_scale = (
                self.orbbec_camera.get_aligned_rgbd()
            )
            if color_image is not None:
                self.camera_images["orbbec"] = color_image
                self.camera_depth_data["orbbec"] = depth_data
                self.camera_depth_data_scale["orbbec"] = orbbec_scale if orbbec_scale is not None else 1000.0
                self.camera_frame_timestamps["orbbec"] = time.time()

                # Update main display if Orbbec is active camera
                if self.active_camera == "orbbec":
                    self.current_depth_data = depth_data
                    self.current_color_image = color_image.copy()
            

        # Process RealSense cameras
        if self.enable_realsense:
            for name, rs_camera in self.realsense_cameras.items():
                for i in range(20):
                    try:
                        image, depth, scale = rs_camera.get_aligned_rgbd()
                        if image is not None and depth is not None:
                            self.camera_images[name] = image
                            self.camera_depth_data[name] = depth
                            self.camera_depth_data_scale[name] = scale
                            self.camera_frame_timestamps[name] = time.time()

                            # Update main display if this RealSense is active camera
                            if self.active_camera == name:
                                self.current_color_image = image.copy()
                                #convert to BGR for cv2 display
                                self.current_color_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                                # RealSense doesn't provide depth in this setup
                                self.current_depth_data = self.camera_depth_data[name]
                            break
                    except Exception as e:
                        print(f"Error getting image from {name}: {e}")
                        continue

        # Update SAM2 masks if enabled
        if self.enable_sam2:
            # First update the active camera if it has streaming
            active_cam = self.active_camera
            if active_cam in self.sam2_segmentators and self.sam2_streaming_started.get(active_cam, False):
                seg = self.sam2_segmentators[active_cam]
                color = self.camera_images.get(active_cam)
                if seg and color is not None:
                    # Update streaming segmentation with current frame; capture overlay for display
                    self._seg_overlay, self.mask_centroid = seg.update_stream_frame(color, obj_id=1)
                    self.masks[active_cam] = seg.get_best_mask()
            
            # Now propagate mask to all other cameras
            if active_cam in self.masks and self.masks[active_cam] is not None:
                active_mask = self.masks[active_cam]
                
                # For each other camera, use the active camera's mask as reference
                for cam, color in self.camera_images.items():
                    if cam == active_cam:
                        continue  # Already updated above
                    
                    if cam not in self.sam2_segmentators:
                        continue
                    
                    # Copy the mask from active camera for now
                    # This is a simple approach - could be improved with proper 3D projection
                    if color is not None:
                        # # Initialize streaming for other cameras if not already done
                        if self.sam2_streaming_started.get(cam, False):
                        
                            # Update streaming for this camera
                            seg = self.sam2_segmentators.get(cam)
                            if seg and self.sam2_streaming_started.get(cam, False):
                                try:
                                    _, _ = seg.update_stream_frame(color, obj_id=1)
                                    self.masks[cam] = seg.get_best_mask()
                                except Exception:
                                    self.masks[cam] = active_mask.copy()
                            else:
                                # No streaming, use active camera's mask as fallback
                                self.masks[cam] = active_mask.copy()
            
            # For cameras without masks yet, get their best mask
            for cam, color in self.camera_images.items():
                if cam not in self.masks or self.masks[cam] is None:
                    seg = self.sam2_segmentators.get(cam)
                    if seg and color is not None:
                        self.masks[cam] = seg.get_best_mask()

        # Update 3D pose reconstruction for all cameras (independent of SAM2)
        reconstructor_dict = {}
        if self.enable_3D_pose_tracker:
            for cam, color in self.camera_images.items():
                if cam not in self.pose_reconstructors:
                    continue
                    
                # Use camera-specific pose reconstructor
                depth = self.camera_depth_data.get(cam)
                if color is None or depth is None:
                    continue
                    
                # Get mask if SAM2 is enabled, otherwise None
                mask = self.masks.get(cam) if self.enable_sam2 else None
                
                # Only use observation keypoints for the camera that CoTracker is bound to
                # Other cameras get None since the keypoints are in a different camera's pixel space
                observation_keypoints = None
                if hasattr(self.cotracker, 'bound_camera') and self.cotracker.bound_camera == cam:
                    observation_keypoints = self.object_observation_keypoints
                
                # Update the camera-specific pose reconstructor
                pose_reconstructor = self.pose_reconstructors[cam]
                
                # Determine correct depth_scale (units per meter)
                depth_scale_param = self.camera_depth_data_scale.get(cam, 1000.0)
                
                reconstructor_dict[cam] = pose_reconstructor.update(
                    color=color,
                    mask=mask,
                    depth=depth,
                    object_observation_keypoints=observation_keypoints,
                    depth_scale=depth_scale_param,
                    force_update=True,
                )
            self.threed_object.append(reconstructor_dict) # store poses per frame
        self.current_frame_poses = reconstructor_dict

        # SAM3D pose estimation (mutually exclusive with ICP — selected via pose_estimator config)
        if self.enable_sam3d and self.enable_sam2 and self.sam3d_reconstructors:
            sam3d_dict = {}
            for cam, sam3d in self.sam3d_reconstructors.items():
                rgb = self.camera_images.get(cam)
                mask = self.masks.get(cam)
                depth = self.camera_depth_data.get(cam)
                depth_scale = self.camera_depth_data_scale.get(cam, 1000.0)

                if rgb is None or mask is None:
                    continue

                try:
                    sam3d_out = sam3d.update(
                        color=rgb,
                        mask=mask,
                        depth=depth,
                        depth_scale=depth_scale,
                    )
                    self.current_sam3d_outputs[cam] = sam3d_out
                    sam3d_dict[cam] = sam3d_out
                except Exception as e:
                    print(f"[SAM3D] Failed on camera {cam}: {e}")
                    self.current_sam3d_outputs[cam] = np.nan
            self.threed_object.append(sam3d_dict)
            self.current_frame_poses = sam3d_dict

        # Create and display main view
        if self.current_color_image is not None:
            display_image = self._create_display_image(self.current_color_image)
            # Add 3D pose overlay to main display
            if self.active_camera in self.current_frame_poses:
                display_image = self._overlay_3d_pose_on_image(
                    self.current_frame_poses[self.active_camera],
                    display_image,
                    self.active_camera
                )

        # Display depth visualization
        if self.current_depth_data is not None:
            depth_colormap = self._create_depth_colormap(self.current_depth_data)
            cv2.imshow(self.depth_window, depth_colormap)

        # --- CoTracker frame ingestion & step ---
        if self.co_tracker_tracking_mode and self.current_color_image is not None:
            # bind once
            if self.cotracker.bound_camera is None:
                self.cotracker.bound_camera = self.active_camera
            if (
                self.active_camera == self.cotracker.bound_camera
                and self.cotracker.is_active
            ):
                ret = self.cotracker.ingest_frame(self.current_color_image)
                if ret is not None and not (isinstance(ret, tuple) and all(x is None for x in ret)):
                    pred_tracks, pred_visibility = ret  # what _process_step() returns

                    # latest frame
                    t_idx = pred_tracks[0].shape[0] - 1
                    pts = pred_tracks[0][t_idx].detach().cpu().numpy()  # (N, 2)
                    vis_t = None
                    if pred_visibility is not None:
                        vis_t = pred_visibility[0][t_idx].detach().cpu().numpy().astype(bool)  # (N,)

                    # --- build a consistent in-bounds + in-mask index ---
                    mask = self.masks.get(self.cotracker.bound_camera)
                    x = pts[:, 0]
                    y = pts[:, 1]
                    
                    if mask is not None:
                        H, W = mask.shape  # mask from the active camera
                        # in-bounds (before integer indexing)
                        in_bounds = (x >= 0) & (y >= 0) & (x < W) & (y < H)

                        # integer pixel coords for mask lookup
                        xi = x.clip(0, W - 1).astype(int)
                        yi = y.clip(0, H - 1).astype(int)

                        # in-SAM mask
                        in_sam = mask[yi, xi].astype(bool)   # force boolean mask

                        # final selection
                        sel = in_bounds & in_sam
                    else:
                        # No mask available, just check bounds using image shape
                        H, W = self.current_color_image.shape[:2]
                        in_bounds = (x >= 0) & (y >= 0) & (x < W) & (y < H)
                        sel = in_bounds
                    pts_sel = pts[sel]
                    if vis_t is None:
                        vis_sel = np.ones((pts_sel.shape[0],), dtype=bool)
                    else:
                        vis_sel = vis_t[sel]  # <-- keep alignment with pts_sel

                    # prepare output with None for invisible (only if you truly need None)
                    cotracker_out = np.empty((pts_sel.shape[0], 2), dtype=object)
                    cotracker_out[:] = None
                    cotracker_out[vis_sel] = pts_sel[vis_sel]

                    self.object_observation_keypoints = cotracker_out.tolist()
                    self.display_image_tracker = self.cotracker.draw_overlays(
                        self.current_color_image)


        # Display segmentation view
        if (
            self.enable_sam2
            and self.show_segmentation
            and self.sam2_segmentators[self.active_camera]
        ):
            pose_data = self.current_frame_poses.get(self.active_camera)
            self._display_segmentation_view(pose_data, self.active_camera)

        # Display individual camera feeds
        self._display_individual_camera_feeds()

        # Display digit frames
        self._display_digit_frames()

        # display only with cotracker frequency if it is initialized, otherwise display with the camera frequency
        if self.co_tracker_tracking_mode and self.cotracker.has_model:
            if self.display_image_tracker is not None:
                cv2.imshow(self.main_window, self.display_image_tracker)
        else:
            cv2.imshow(self.main_window, display_image)

        # Record data if enabled
        if self.enable_recording:
            self._record_frame()

    def _display_segmentation_view(self, pose_data=None, camera_name=None):
        """Display streaming segmentation overlay in separate window."""
        if camera_name is None:
            camera_name = self.active_camera
            
        if (
            not self.sam2_segmentators.get(camera_name)
            or self.current_color_image is None
        ):
            return

        # Convert image to RGB if active camera is a RealSense (contains 'rs')
        overlay = self.current_color_image.copy()
        if "rs" in camera_name:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        # Only display overlay if streaming is active
        if self.sam2_streaming_started.get(camera_name, False):
            # Reuse overlay computed in _process_all_frames — do not call update_stream_frame again
            overlay = self._seg_overlay if self._seg_overlay is not None else overlay
            overlay = self._overlay_3d_pose_on_image(pose_data, overlay, camera_name)

        else:
            overlay = self.current_color_image.copy()
            # Still add 3D pose overlay even if segmentation streaming is not active
            if pose_data is not None:
                overlay = self._overlay_3d_pose_on_image(pose_data, overlay, camera_name)

        if overlay is not None:
            cv2.imshow(self.segmentation_window, overlay)

    def _overlay_3d_pose_on_image(self, pose_data, overlay, camera_name):
        """Overlay 3D pose axes on image for specified camera."""
        if pose_data is None:
            return overlay
            
        pose_matrix = pose_data.pose_matrix
        if pose_matrix is not None:
            if np.allclose(pose_matrix, np.eye(4), atol=1e-6):
                return overlay  # Skip overlay for identity pose
            
            axis_length = 0.1
            # Apply inverse of cam2robot on the pose
            cam2robot_inv = np.linalg.inv(self.camera_extrinsics[camera_name])
            pose_in_camera_frame = np.dot(cam2robot_inv, pose_matrix)
            # convert intr to OpenCV format from Open3D
            intr = self.cfg.CAMERA_INTRINSICS[camera_name]
            # OpenCV intrinsic matrix
            intr_cv = np.array(
                [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
                dtype=float,
            )
            # get rvec from pose_in_camera_frame
            rvec = R.from_matrix(pose_in_camera_frame[:3, :3]).as_rotvec()
            tvec = pose_in_camera_frame[:3, 3]
            overlay = cv2.drawFrameAxes(
                overlay,
                intr_cv,
                np.zeros((4, 1)),  # Assuming no distortion
                rvec,
                tvec,
                axis_length,
                3,
            )
        return overlay

    def _display_individual_camera_feeds(self):
        """Display individual camera feeds in separate windows."""
        # Display Orbbec camera
        if self.enable_orbbec and "orbbec" in self.camera_images:
            image = self.camera_images["orbbec"]
            display_image = image.copy()
            
            # Add 3D pose overlay if available (before resize to use correct intrinsics)
            if hasattr(self, 'current_frame_poses') and "orbbec" in self.current_frame_poses:
                display_image = self._overlay_3d_pose_on_image(
                    self.current_frame_poses["orbbec"],
                    display_image,
                    "orbbec"
                )
            
            # Resize for display
            display_image = cv2.resize(display_image, (640, 480))
            
            # Add active indicator (after resize)
            if self.active_camera == "orbbec":
                cv2.putText(
                    display_image,
                    "ACTIVE",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
            
            cv2.imshow(self.orbbec_window, display_image)
        
        # Display RealSense cameras
        for name, window_name in self.realsense_windows.items():
            if name in self.camera_images:
                image = self.camera_images[name]
                display_image = image.copy()
                
                # Add 3D pose overlay if available (before resize and color conversion to use correct intrinsics)
                if hasattr(self, 'current_frame_poses') and name in self.current_frame_poses:
                    display_image = self._overlay_3d_pose_on_image(
                        self.current_frame_poses[name],
                        display_image,
                        name
                    )
                
                # Resize for display
                display_image = cv2.resize(display_image, (640, 480))
                
                # convert to BGR for cv2 display
                display_image = cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR)

                # Add active indicator (after resize)
                if self.active_camera == name:
                    cv2.putText(
                        display_image,
                        "ACTIVE",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                
                cv2.imshow(window_name, display_image)

    def _create_display_image(self, color_image: np.ndarray) -> np.ndarray:
        """Create display image with control instructions overlay."""
        display_image = color_image.copy()

        # Add semi-transparent overlay for instructions
        overlay = display_image.copy()
        cv2.rectangle(overlay, (10, 10), (450, 400), (0, 0, 0), -1)
        display_image = cv2.addWeighted(display_image, 0.8, overlay, 0.2, 0)

        # Add instruction text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        color = (255, 255, 255)
        thickness = 1

        y_offset = 30
        for instruction in self.instructions:
            cv2.putText(
                display_image,
                instruction,
                (20, y_offset),
                font,
                font_scale,
                color,
                thickness,
            )
            y_offset += 25

        # Add current robot status
        try:
            pose = self.robot.call("get_pose_matrix")["pose_matrix"]
            gripper_width = self.robot.call("get_gripper_width")["gripper_width"]

            status_text = [
            f"Active Camera: {self.active_camera.upper()}",
            f"Robot Position: [{pose[0][3]:.3f}, {pose[1][3]:.3f}, {pose[2][3]:.3f}]",
            f"Gripper Width: {gripper_width:.3f}",
            f"Recording: {'ON' if self.enable_recording else 'OFF'}",
            f"Segmentation Mode: {'ON' if self.segmentation_mode else 'OFF'}",
            f"SAM2: {'Available' if (self.enable_sam2 and self.sam2_segmentators.get(self.active_camera)) else 'Unavailable'}",
            f"Step (pos/rot/grip): {self.cfg.CONTROL_INCREMENT:.3f} / {self.cfg.ROTATION_INCREMENT:.3f} / {self.cfg.GRIPPER_INCREMENT:.3f}",
            ]


            y_offset += 20
            for text in status_text:
                cv2.putText(
                    display_image,
                    text,
                    (20, y_offset),
                    font,
                    font_scale,
                    (0, 255, 255),
                    thickness,
                )
                y_offset += 20

        except Exception as e:
            cv2.putText(
                display_image,
                f"Robot Status: ERROR{e}",
                (20, y_offset),
                font,
                font_scale,
                (0, 0, 255),
                thickness,
            )

        return display_image

    def _create_depth_colormap(self, depth_data: np.ndarray) -> np.ndarray:
        """Create colorized depth visualization."""
        # Normalize depth data for visualization
        depth_normalized = np.zeros_like(depth_data, dtype=np.uint8)
        valid_depth = (depth_data > self.cfg.MIN_DEPTH[self.active_camera]) & (
            depth_data < self.cfg.MAX_DEPTH[self.active_camera]
        )

        if np.any(valid_depth):
            depth_min = np.min(depth_data[valid_depth])
            depth_max = np.max(depth_data[valid_depth])
            depth_normalized[valid_depth] = (
                (depth_data[valid_depth] - depth_min) / (depth_max - depth_min) * 255
            ).astype(np.uint8)

        # Apply colormap
        depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

        # Resize to match main window if needed
        if (
            self.current_color_image is not None
            and depth_colormap.shape[:2] != self.current_color_image.shape[:2]
        ):
            depth_colormap = cv2.resize(
                depth_colormap,
                (self.current_color_image.shape[1], self.current_color_image.shape[0]),
            )

        return depth_colormap

    @staticmethod
    def _depth_to_meters(raw_depth, scale: float):
        """Convert a raw depth value to meters given a camera's depth scale.

        Depth scale conventions differ by camera driver: some report a
        divisor (e.g. 1000 for mm-per-meter) while others report a
        multiplier (e.g. RealSense's meters-per-unit, ~1e-4). Since a
        divisor is always >= 1 and a multiplier is always < 1 for real
        sensors, branching on that avoids hardcoding which convention a
        given camera uses.
        """
        return raw_depth * scale if scale < 1.0 else raw_depth / scale

    def _record_frame(self):
        """Record current frame data from all cameras."""
        try:
            if self.force_mode:
                # record timestamp
                self.recordings["timestamps"].append(time.time())

                # record digit frames only
                for side, digit in self.digit_sensors.items():
                    try:
                        frame = digit.get_frame()
                        self.recordings[f"digit_{side}_frames"].append(frame)
                    except Exception:
                        self.recordings[f"digit_{side}_frames"].append(None)

                # record ONLY D435 camera when in force mode since it's the one used for force control and to save resources
                if "rs_D435" in self.camera_images:
                    self.recordings["rsD435_color_images"].append(self.camera_images["rs_D435"])
                else:
                    self.recordings["rsD435_color_images"].append(None)

                if "rs_D435" in self.camera_depth_data:
                    self.recordings["rsD435_depth_data"].append(self.camera_depth_data["rs_D435"])
                else:
                    self.recordings["rsD435_depth_data"].append(None)

                if "rs_D435" in self.camera_depth_data_scale:
                    self.recordings["rsD435_depth_scale"].append(
                        self.camera_depth_data_scale["rs_D435"]
                    )
                else:
                    self.recordings["rsD435_depth_scale"].append(None)

                # robot/gripper state optional — NaN-shaped sentinels (not None) so
                # these stay real numeric ndarrays; mixing None into an ndarray-valued
                # field is what causes np.savez's inhomogeneous-shape crash.
                self.recordings["robot_poses"].append(np.full((4, 4), np.nan))
                self.recordings["robot_joint_states"].append(np.full(7, np.nan))
                self.recordings["gripper_widths"].append(np.nan)

                # Keep every other recording key index-aligned with timestamps even
                # though force mode doesn't collect this data — None is safe here
                # since these fields are scalars/dicts, not ndarrays (see save_recordings).
                self.recordings["active_camera"].append(self.active_camera)
                self.recordings["segmentation_masks"].append(None)
                self.recordings["segmentation_points"].append(None)
                self.recordings["orbbec_color_images"].append(None)
                self.recordings["orbbec_depth_data"].append(None)
                self.recordings["rsD405_color_images"].append(None)
                self.recordings["rsD405_depth_data"].append(None)
                self.recordings["rsD405_depth_scale"].append(np.nan)

                self.current_frame_idx += 1
                return
        except Exception as e:
            print(f"Error recording force-mode frame: {e}")
        
        try:
          
            if self.enable_3D_pose_tracker and self.pose_reconstructors is not None:
                self.recordings["threed_object"] = self.threed_object
            self.recordings["timestamps"].append(time.time())
            self.recordings["robot_poses"].append(
                self.robot.call("get_pose_matrix")["pose_matrix"]
            )
            self.recordings["robot_joint_states"].append(
                self.robot.call("get_joint_position")["joint_positions"]
            )
            self.recordings["gripper_widths"].append(
                self.robot.call("get_gripper_width")["gripper_width"]
            )
            self.recordings["active_camera"].append(self.active_camera)

            if self.enable_sam2 and self.sam2_segmentators:
                masks = {}
                points = {}
                for cam, segmentator in self.sam2_segmentators.items():
                    best_mask = segmentator.get_best_mask()
                    masks[cam] = best_mask
                    points[cam] = self.sam2_prompt_points.get(cam, [])
                self.recordings["segmentation_masks"].append(masks)
                self.recordings["segmentation_points"].append(points)
            else:
                self.recordings["segmentation_masks"].append(None)
                self.recordings["segmentation_points"].append(None)
            # Record Orbbec data
            if "orbbec" in self.camera_images:
                self.recordings["orbbec_color_images"].append(
                    self.camera_images["orbbec"]
                )
            else:
                self.recordings["orbbec_color_images"].append(None)

            if "orbbec" in self.camera_depth_data:
                self.recordings["orbbec_depth_data"].append(
                    self.camera_depth_data["orbbec"]
                )
            else:
                self.recordings["orbbec_depth_data"].append(None)

            # Record RealSense data
            for rs_name, suffix in [("rs_D435", "D435"), ("rs_D405", "D405")]:
                if rs_name in self.camera_images:
                    self.recordings[f"rs{suffix}_color_images"].append(self.camera_images[rs_name])
                else:
                    self.recordings[f"rs{suffix}_color_images"].append(None)

                if rs_name in self.camera_depth_data:
                    self.recordings[f"rs{suffix}_depth_data"].append(self.camera_depth_data[rs_name])
                else:
                    self.recordings[f"rs{suffix}_depth_data"].append(None)

                if rs_name in self.camera_depth_data_scale:
                    self.recordings[f"rs{suffix}_depth_scale"].append(self.camera_depth_data_scale[rs_name])
                else:
                    self.recordings[f"rs{suffix}_depth_scale"].append(None)

            # Record digit frames if available
            for side, digit in self.digit_sensors.items():
                try:
                    frame = digit.get_frame()
                    self.recordings[f"digit_{side}_frames"].append(frame)
                except Exception as e:
                    print(f"Error getting frame from digit_{side}: {e}")
                    self.recordings[f"digit_{side}_frames"].append(None)

            self.current_frame_idx += 1

        except Exception as e:
            print(f"Error recording frame: {e}")

    def _display_digit_frames(self):
        """Display digit sensor frames in separate windows."""
        for side, digit in self.digit_sensors.items():
            try:
                frame = digit.get_frame()
                cv2.imshow(f"Digit {side.capitalize()}", frame)
            except Exception as e:
                print(f"Error displaying frame from digit_{side}: {e}")
                pass

    def _initialize_opencv_windows(self):
        """Initialize OpenCV windows with mouse callback."""
        cv2.namedWindow(self.main_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.depth_window, cv2.WINDOW_NORMAL)

        # Initialize segmentation window if SAM2 is enabled
        if self.enable_sam2:
            cv2.namedWindow(self.segmentation_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.segmentation_window, 640, 480)

        # Initialize Orbbec window
        if self.enable_orbbec:
            cv2.namedWindow(self.orbbec_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.orbbec_window, 640, 480)

        # Initialize RealSense windows
        for window_name in self.realsense_windows.values():
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 640, 480)

        # Resize main windows
        cv2.resizeWindow(
            self.main_window,
            self.cfg.CAMERA_RESOLUTIONS[self.active_camera][0],
            self.cfg.CAMERA_RESOLUTIONS[self.active_camera][1],
        )
        cv2.resizeWindow(self.depth_window, 640, 480)

        # Set mouse callback for main window
        cv2.setMouseCallback(self.main_window, self._mouse_callback)

        # Position windows
        cv2.moveWindow(self.main_window, 0, 0)
        cv2.moveWindow(
            self.depth_window, self.cfg.CAMERA_RESOLUTIONS[self.active_camera][0] + 10, 0
        )

        # Position segmentation window if enabled
        if self.enable_sam2:
            cv2.moveWindow(
                self.segmentation_window,
                self.cfg.CAMERA_RESOLUTIONS[self.active_camera][0] + 10,
                500,
            )

        # Position Orbbec window
        if self.enable_orbbec:
            cv2.moveWindow(self.orbbec_window, 0, 500)

        # Position RealSense windows
        start_offset = 650 if self.enable_orbbec else 0
        for i, window_name in enumerate(self.realsense_windows.values()):
            cv2.moveWindow(window_name, start_offset + 650 * i, 500)

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks for point-and-click movement and segmentation."""
        if (
            self.segmentation_mode
            and self.enable_sam2
            and len(self.sam2_model_cfg) > 0  # just making sure cfg exists
        ):
            if event == cv2.EVENT_LBUTTONDOWN:
                print(f"Added foreground point at ({x}, {y})")

                # Reset prompt points for active camera on each click
                self.sam2_prompt_points[self.active_camera] = [(x, y)]

                # Recreate the segmentator for active camera
                seg = SAM2Segmentator(
                    model_cfg=self.sam2_model_cfg,
                    checkpoint_path=self.sam2_checkpoint,
                )
                self.sam2_segmentators[self.active_camera] = seg
                print(f"SAM2 segmentation reinitialized for camera: {self.active_camera}")

                # Start fresh segmentation streaming for active camera
                self.sam2_segmentators[self.active_camera].start_streaming_prompt(
                    frame=self.current_color_image,
                    points=self.sam2_prompt_points[self.active_camera],
                    labels=[1],
                    obj_id=1,
                )

                self.sam2_streaming_started[self.active_camera] = True
                print("Started SAM2 streaming segmentation for active camera.")
                return



        # Original mouse functionality for point-and-click movement
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Only allow mouse control when depth data is available
        if self.current_depth_data is None:
            print("Mouse control not available, no depth data")
            return

        try:
            # Get window size to convert coordinates
            if self.current_color_image is None:
                return

            img_height, img_width = self.current_color_image.shape[:2]

            # Convert window coordinates to image coordinates
            pixel_x = int(x * img_width / self.cfg.CAMERA_RESOLUTIONS[self.active_camera][0])
            pixel_y = int(y * img_height / self.cfg.CAMERA_RESOLUTIONS[self.active_camera][1])

            if (
                pixel_y < 0
                or pixel_y >= self.current_depth_data.shape[0]
                or pixel_x < 0
                or pixel_x >= self.current_depth_data.shape[1]
            ):
                print("Click outside image bounds")
                return

            pixel_z = self.current_depth_data[pixel_y, pixel_x]
            if (
                pixel_z <= self.cfg.MIN_DEPTH[self.active_camera]
                or pixel_z >= self.cfg.MAX_DEPTH[self.active_camera]
            ):
                print("Invalid depth value")
                print(
                    f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm or 0.1mm for {self.active_camera}"
                )
                return

            # Use the appropriate camera extrinsics
            camera_extrinsics = self.camera_extrinsics.get(
                self.active_camera, np.eye(4)
            )

            scale = self.camera_depth_data_scale.get(self.active_camera)
            print(f"Using scale: {scale} for camera: {self.active_camera}")

            depth_m = self._depth_to_meters(pixel_z, scale)
            translation = [
                (pixel_x - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"])
                * depth_m
                / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"],
                (pixel_y - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"])
                * depth_m
                / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"],
                depth_m,
            ]

            # Apply camera extrinsics
            translation = (
                np.dot(camera_extrinsics[:3, :3], translation)
                + camera_extrinsics[:3, 3]
            )

            # Get current orientation
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            current_rotation = current_pose[:3, :3]

            # if z-component smaller than 0.05 set it to 0.05
            if translation[2] < 0.05:
                translation[2] = 0.05

            print(f"Moving to: {translation.tolist()}")
            result = self.robot.call(
                "set_cartesian_position",
                {
                    "position": translation.tolist(),
                    "orientation": current_rotation.tolist(),
                },
            )
            if "error" in result.keys() and result["error"] is not None:
                result = self.robot.call("automatic_error_recovery")
            print(result)

        except Exception as e:
            print(f"Error in mouse callback: {e}")

    def _run_force_model(self):
        # this runs in a background thread
        tactile_images = self.force_controller.run()

        # Store tactile images into recordings if enabled
        if self.enable_recording and self.recordings is not None:
            self.recordings.setdefault("sparsh_tactile_images", [])
            self.recordings["sparsh_tactile_images"].extend(tactile_images)

        # Hand the result back to the main loop (we only use it as a signal)
        self._force_queue.put(tactile_images)

    def _handle_keyboard_input(self, key: int) -> bool:
        """Handle keyboard input for robot control. Returns True to continue, False to quit."""
        try:
            # Quit on 'e'
            if key == ord("e"):
                return False

            # Camera switching
            if key == ord("1"):
                if self.enable_orbbec:
                    self.active_camera = "orbbec"
                    print("Switched to Orbbec camera")
                    cv2.resizeWindow(
                        self.main_window,
                        self.cfg.CAMERA_RESOLUTIONS["orbbec"][0],
                        self.cfg.CAMERA_RESOLUTIONS["orbbec"][1],
                    )
                return True
            elif key == ord("2"):
                if "rs_D435" in self.realsense_cameras:
                    self.active_camera = "rs_D435"
                    print("Switched to RealSense camera 1")
                    # resize main window to match RealSense camera resolution
                    cv2.resizeWindow(
                        self.main_window,
                        self.cfg.CAMERA_RESOLUTIONS["rs_D435"][0],
                        self.cfg.CAMERA_RESOLUTIONS["rs_D435"][1],
                    )
                return True
            elif key == ord("3"):
                if "rs_D405" in self.realsense_cameras:
                    self.active_camera = "rs_D405"
                    print("Switched to RealSense camera 2")
                    cv2.resizeWindow(
                        self.main_window,
                        self.cfg.CAMERA_RESOLUTIONS["rs_D405"][0],
                        self.cfg.CAMERA_RESOLUTIONS["rs_D405"][1],
                    )
                return True

            # -------- RoMa controls --------
            # TODO: works only when sam is active
            elif key == ord("4"):
                roma_set_image_from_active(self, "A")
                return True
            elif key == ord("5"):
                roma_set_image_from_active(self, "B")
                return True
            elif key == ord("6"):
                ok = roma_launch_clicks_and_run(self)
                if ok:
                    roma_show_window(self)
                return True
            elif key == ord("7"):
                roma_show_window(self)
                return True
            elif key == ord("8"):
                roma_push_matches_to_tracker(self)
                return True
            # --------------------------------

            # Home robot on ESC
            if key == 27:
                print("ESC pressed, homing robot...")
                print(self.robot.call("home_robot"))
                return True

            # SAM2 segmentation controls
            if self.enable_sam2:
                if key == ord("v"):  # Toggle segmentation mode
                    self.segmentation_mode = not self.segmentation_mode
                    print(
                        f"Segmentation mode {'enabled' if self.segmentation_mode else 'disabled'}"
                    )
                    return True
                elif key == ord("x"):  # Toggle segmentation overlay
                    self.show_segmentation = not self.show_segmentation
                    print(
                        f"Segmentation overlay {'shown' if self.show_segmentation else 'hidden'}"
                    )
                    if not self.show_segmentation:
                        cv2.destroyWindow(self.segmentation_window)
                    return True

            # Toggle tracking mode: 'c'
            if key == ord("c"):
                # If Shift+C (capital C) pressed, hard reset
                self.cotracker.ensure_loaded()
                self.cotracker.start(
                    bound_camera=self.active_camera,
                    seed_frame_rgb=self.current_color_image,
                )
                if not self.cotracker.launch_click_ui_and_set_queries(
                    self.current_color_image
                ):
                    self.cotracker.reset()
                    self.co_tracker_tracking_mode = False
                else:
                    self.co_tracker_tracking_mode = True
                    self.cotracker.resume()
                return True

            if key == ord("9"):  # pick target reference indices
                try:
                    if not (self.enable_3D_pose_tracker and self.pose_reconstructors):
                        print("Pose reconstructors not available.")
                        return True
                    # Use the active camera's reconstructor
                    if self.active_camera not in self.pose_reconstructors:
                        print(f"No pose reconstructor for active camera: {self.active_camera}")
                        return True
                    
                    # fetch the target geometry from the tracker
                    tracker = self.pose_reconstructors[self.active_camera].tracker
                    target_geom = getattr(tracker, "target_pcd", None) or getattr(tracker, "target_pcd_raw", None)
                    if target_geom is None:
                        print("No target geometry found on tracker.")
                        return True

                    print("Open3D: Shift+Click to pick points. Press 'Q' when done.")
                    picked = pick_reference_indices(target_geom)
                    if picked.size == 0:
                        print("No indices picked.")
                        return True

                    self.target_ref_indices = picked
                    print(f"Picked reference indices: {self.target_ref_indices}")
                    # Set reference indices for all cameras
                    for cam, reconstructor in self.pose_reconstructors.items():
                        reconstructor.set_reference_indices(self.target_ref_indices)
                        print(f"Set reference indices for {cam}")
                    print(f"Picked {picked.size} target indices.")
                except Exception as e:
                    print(f"Reference picking failed: {e}")
                return True
            
            if key == ord(
                "y"
            ):  # pick target reference indices from IMAGE (main camera)
                try:
                    if not (self.enable_3D_pose_tracker and self.pose_reconstructors):
                        print("Pose reconstructors not available.")
                        return True
                    
                    # Use the active camera's reconstructor
                    if self.active_camera not in self.pose_reconstructors:
                        print(f"No pose reconstructor for active camera: {self.active_camera}")
                        return True

                    tracker = self.pose_reconstructors[self.active_camera].tracker
                    target_geom = getattr(tracker, "target_pcd", None) or getattr(
                        tracker, "target_pcd_raw", None
                    )
                    if target_geom is None:
                        print("No target geometry found on tracker.")
                        return True
                    if not isinstance(target_geom, o3d.geometry.PointCloud):
                        print("target geometry must be a PointCloud for index mapping.")
                        return True

                    # --- Provide your main camera params here ---
                    # Example placeholders; replace with your real values/sources:
                    fx, fy, cx, cy = (
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"],
                    )
                    width, height = self.cfg.CAMERA_RESOLUTIONS[self.active_camera]

                    K = (fx, fy, cx, cy)

                    T_cam_world = self.camera_extrinsics.get(self.active_camera, np.eye(4))

                    print("Render: click to pick; press 'q' when done.")
                    color, depth = render_geometry_from_camera(
                        target_geom,
                        K=K,
                        width=width,
                        height=height,
                        T_cam_world=T_cam_world,
                    )
                    picked = pick_reference_indices_on_image_from_camera(
                        target_pcd=target_geom,
                        K=K,
                        width=width,
                        height=height,
                        T_cam_world=T_cam_world,
                        match_radius=0.01,  # meters; tune for your data density
                    )

                    if picked.size == 0:
                        print("No indices picked.")
                        return True

                    self.target_ref_indices = picked
                    print(f"Picked reference indices: {self.target_ref_indices}")
                    # Set reference indices for all cameras
                    for cam, reconstructor in self.pose_reconstructors.items():
                        reconstructor.set_reference_indices(self.target_ref_indices)
                        print(f"Set reference indices for {cam}")
                    print(f"Picked {picked.size} target indices.")

                    # set roma image from image
                    roma_set_image_from_image("A", color)
                except Exception as e:
                    print(f"Reference picking (image-based) failed: {e}")
                return True

            # Check if robot is moving
            if not self._is_robot_stationary():
                print("Robot is still moving, please wait...")
                return True

            # Pause/Resume tracking: 'p'
            if key == ord("p") and self.co_tracker_tracking_mode:
                if self.cotracker.is_active:
                    self.cotracker.pause()
                else:
                    self.cotracker.resume()
                print(f"Tracking {'resumed' if self.co_tracker_tracker_active else 'paused'}")
                return True

            # Get current pose
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            current_translation = current_pose[:3, 3].copy()
            current_rotation = current_pose[:3, :3].copy()

            # ------- Step size adjustment hotkeys -------
            # sensible bounds (edit to taste)
            POS_MIN, POS_MAX = 0.001, 0.200     # meters per keypress
            ROT_MIN, ROT_MAX = 0.010, 0.500     # radians per keypress
            GRIP_MIN, GRIP_MAX = 0.001, 0.500   # normalized units per keypress
            GRIP_STEP_CHANGE = 0.001

            # Position step: [ / ]
            if key == ord('['):
                self.cfg.CONTROL_INCREMENT = max(POS_MIN, self.cfg.CONTROL_INCREMENT - 0.005)
                print(f"Position step: {self.cfg.CONTROL_INCREMENT:.3f} m")
                return True
            elif key == ord(']'):
                self.cfg.CONTROL_INCREMENT = min(POS_MAX, self.cfg.CONTROL_INCREMENT + 0.005)
                print(f"Position step: {self.cfg.CONTROL_INCREMENT:.3f} m")
                return True

            # Rotation step: ' / ;
            elif key == ord("'"):
                self.cfg.ROTATION_INCREMENT = max(ROT_MIN, self.cfg.ROTATION_INCREMENT - 0.050)
                print(f"Rotation step: {self.cfg.ROTATION_INCREMENT:.3f} rad")
                return True
            elif key == ord(';'):
                self.cfg.ROTATION_INCREMENT = min(ROT_MAX, self.cfg.ROTATION_INCREMENT + 0.050)
                print(f"Rotation step: {self.cfg.ROTATION_INCREMENT:.3f} rad")
                return True

            # Gripper step: , / .
            elif key == ord(','):
                self.cfg.GRIPPER_INCREMENT = max(GRIP_MIN, self.cfg.GRIPPER_INCREMENT - GRIP_STEP_CHANGE)
                print(f"Gripper step: {self.cfg.GRIPPER_INCREMENT:.3f}")
                return True
            elif key == ord('.'):
                self.cfg.GRIPPER_INCREMENT = min(GRIP_MAX, self.cfg.GRIPPER_INCREMENT + GRIP_STEP_CHANGE)
                print(f"Gripper step: {self.cfg.GRIPPER_INCREMENT:.3f}")
                return True

            # Reset all steps: 0
            elif key == ord('0'):
                self.cfg.CONTROL_INCREMENT = self.default_control_increment
                self.cfg.ROTATION_INCREMENT = self.default_rotation_increment
                self.cfg.GRIPPER_INCREMENT = self.default_gripper_increment
                print(
                    f"Steps reset → pos {self.cfg.CONTROL_INCREMENT:.3f} m, "
                    f"rot {self.cfg.ROTATION_INCREMENT:.3f} rad, "
                    f"grip {self.cfg.GRIPPER_INCREMENT:.3f}"
                )
                return True
            # --------------------------------------------

            # Handle movement keys
            if key == ord("d"):  # Move +X
                current_translation[0] += self.cfg.CONTROL_INCREMENT
            elif key == ord("a"):  # Move -X
                current_translation[0] -= self.cfg.CONTROL_INCREMENT
            elif key == ord("w"):  # Move +Y
                current_translation[1] += self.cfg.CONTROL_INCREMENT
            elif key == ord("s"):  # Move -Y
                current_translation[1] -= self.cfg.CONTROL_INCREMENT
            elif key == ord("q"):  # Move +Z
                current_translation[2] += self.cfg.CONTROL_INCREMENT
            elif key == ord("z"):  # Move -Z
                current_translation[2] -= self.cfg.CONTROL_INCREMENT

            # Handle rotation keys — compose incremental rotation in robot base frame
            elif key == ord("i"):  # Rotate +Z
                current_rotation = R.from_euler("z",  self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation
            elif key == ord("k"):  # Rotate -Z
                current_rotation = R.from_euler("z", -self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation
            elif key == ord("l"):  # Rotate +Y
                current_rotation = R.from_euler("y",  self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation
            elif key == ord("j"):  # Rotate -Y
                current_rotation = R.from_euler("y", -self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation
            elif key == ord("u"):  # Rotate +X
                current_rotation = R.from_euler("x",  self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation
            elif key == ord("o"):  # Rotate -X
                current_rotation = R.from_euler("x", -self.cfg.ROTATION_INCREMENT).as_matrix() @ current_rotation

            # Handle gripper controls
            elif key == ord("t"):  # Open gripper
                self._adjust_gripper(self.cfg.GRIPPER_INCREMENT)
                return True
            elif key == ord("r"):  # Close gripper
                self._adjust_gripper(-self.cfg.GRIPPER_INCREMENT)
                return True
            elif key == ord("b"):  # Gripper open command
                print(self.robot.call("gripper_open"))
                return True
            elif key == ord("n"):  # Gripper close command
                print(self.robot.call("gripper_close"))
                return True
            # adjust gripper with force control
            elif key == ord("f"):  # start the force controller in a background thread
                if self._force_thread is not None and self._force_thread.is_alive():
                    print("Force controller already running; ignoring 'f'.")
                    return True

                self.force_start_frame_idx = self.current_frame_idx

                # Enter force mode → main loop stops processing/recording
                self.force_mode = True
                self._force_stop_event.clear()

                # Start force model in a background thread
                self._force_thread = threading.Thread(
                    target=self._run_force_model,
                    daemon=True,
                )
                self._force_running = True
                self._force_thread.start()

                print(f"*** Starting force controller at frame index {self.force_start_frame_idx} ***")
                return True
            elif key == ord("m"):
                # go to mask centroid
                if self.mask_centroid is None:
                    print("No mask centroid available")
                    return True
                print(f"Moving to mask centroid: {self.mask_centroid}")
                # Get window size to convert coordinates
                if self.current_color_image is None:
                    return True

                img_height, img_width = self.current_color_image.shape[:2]

                # Convert window coordinates to image coordinates
                pixel_x = int(
                    self.mask_centroid[0]
                    * img_width
                    / self.cfg.CAMERA_RESOLUTIONS[self.active_camera][0]
                )
                pixel_y = int(
                    self.mask_centroid[1]
                    * img_height
                    / self.cfg.CAMERA_RESOLUTIONS[self.active_camera][1]
                )

                if (
                    pixel_y < 0
                    or pixel_y >= self.current_depth_data.shape[0]
                    or pixel_x < 0
                    or pixel_x >= self.current_depth_data.shape[1]
                ):
                    print("Click outside image bounds")
                    return True

                pixel_z = self.current_depth_data[pixel_y, pixel_x]
                if (
                    pixel_z <= self.cfg.MIN_DEPTH[self.active_camera]
                    or pixel_z >= self.cfg.MAX_DEPTH[self.active_camera]
                ):
                    print("Invalid depth value")
                    print(f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm")
                    return True

                # Use the appropriate camera extrinsics
                camera_extrinsics = self.camera_extrinsics.get(
                    self.active_camera, np.eye(4)
                )


                scale = self.camera_depth_data_scale.get(self.active_camera, 1000.0)

                # Calculate 3D position
                depth_m = self._depth_to_meters(pixel_z, scale)
                translation = [
                    (pixel_x - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"])
                    * depth_m
                    / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"],
                    (pixel_y - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"])
                    * depth_m
                    / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"],
                    depth_m,
                ]

                # Apply camera extrinsics
                current_translation = (
                    np.dot(camera_extrinsics[:3, :3], translation)
                    + camera_extrinsics[:3, 3]
                )

                # Get current orientation
                current_pose = np.array(
                    self.robot.call("get_pose_matrix")["pose_matrix"]
                )
                current_rotation = current_pose[:3, :3]

                # if z-component smaller than 0.05 set it to 0.05
                if current_translation[2] < 0.05:
                    current_translation[2] = 0.05

            # Handle mode switches
            elif key == ord("g"):  # Enable guiding mode
                print(self.robot.call("set_guiding_mode", True))
                return True
            elif key == ord("h"):  # Disable guiding mode
                print(self.robot.call("set_guiding_mode", False))
                return True
            else:
                return True

            # Execute movement
            
            result = self.robot.call(
            "set_cartesian_position",
            {
                "position": current_translation.tolist(),
                "orientation": current_rotation.tolist(),
            },
            )
            if "error" in result.keys() and result["error"] is not None:
                result = self.robot.call("automatic_error_recovery")
            print(result)

        except Exception as e:
            print(f"Error in keyboard input handler: {e}")

        return True

    def _adjust_gripper(self, delta: float):
        """Adjust gripper width by delta amount."""
        try:
            current_width = self.robot.call("get_gripper_width")["gripper_width"]
            print(f"Current gripper width: {current_width:.2f}")
            new_width = float(np.clip(current_width + delta, 0, 1))
            result = self.robot.call("set_gripper_width", new_width)
            print(f"Gripper width: {current_width:.2f} -> {new_width:.2f}")
            print(result)
        except Exception as e:
            print(f"Error adjusting gripper: {e}")

    def _is_robot_stationary(self) -> bool:
        """Check if robot is stationary."""
        try:
            velocities = self.robot.call("get_joint_velocity")["joint_velocity"]
            return np.all(np.abs(velocities) < 0.006)
        except Exception as e:
            print(f"Error checking robot velocity: {e}")
            return False

    def _print_instructions(self):
        """Print control instructions to console."""
        print("\n" + "=" * 60)
        for instruction in self.instructions:
            print(instruction)
        print("=" * 60 + "\n")

    def _merge_recording_chunks(
        self, chunk_paths: List[str], final_filename: str, metadata: dict
    ) -> None:
        """Merge chunked recording .npz files into a single final .npz.

        Reads and concatenates one array key at a time across all chunks —
        rather than loading every key's full-session array simultaneously —
        so peak memory during merge stays bounded to one key's worth of
        data. Chunks are left untouched on disk unless the merge fully
        succeeds, so a failed/interrupted merge can simply be retried.
        """
        tmp_filename = final_filename[: -len(".npz")] + ".merge.tmp.npz"
        with np.load(chunk_paths[0], allow_pickle=True) as first_chunk:
            keys = list(first_chunk.files)

        try:
            with zipfile.ZipFile(
                tmp_filename, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
            ) as zf:
                for key in keys:
                    parts = []
                    for chunk_path in chunk_paths:
                        with np.load(chunk_path, allow_pickle=True) as data:
                            parts.append(data[key])
                    merged = np.concatenate(parts, axis=0)
                    del parts
                    with zf.open(f"{key}.npy", mode="w", force_zip64=True) as fh:
                        npy_format.write_array(fh, merged, allow_pickle=True)
                    del merged

                with zf.open("metadata.npy", mode="w", force_zip64=True) as fh:
                    npy_format.write_array(fh, np.array(metadata, dtype=object), allow_pickle=True)
            os.replace(tmp_filename, final_filename)
        except BaseException:
            try:
                os.remove(tmp_filename)
            except OSError:
                pass
            raise

        for chunk_path in chunk_paths:
            try:
                os.remove(chunk_path)
            except OSError:
                pass

    def save_recordings(self, filename: Optional[str] = None):
        """Save recorded data to file."""
        if not self.enable_recording or not self.recordings:
            print("No recordings to save")
            return

        if filename is None:
            filename = f"recording_{int(time.time())}.npz"

        self.recordings["metadata"]["total_frames"] = len(self.recordings["timestamps"])
        self.recordings["metadata"]["recording_duration"] = (
            self.recordings["timestamps"][-1] - self.recordings["timestamps"][0]
            if self.recordings["timestamps"]
            else 0
        )
        self.recordings["metadata"]["cameras_used"] = list(self.camera_images.keys())
        self.recordings["metadata"]["realsense_serials"] = self.cfg.REALSENSE_SERIALS
        self.recordings["metadata"]["camera_extrinsics"] = {
            cam: mat.tolist() for cam, mat in self.camera_extrinsics.items()
        }
        self.recordings["metadata"]["config"] = OmegaConf.to_container(self.cfg, resolve=True)

        try:
            i = 0
            save_dir = self.cfg.save_dir
            object_name = self.cfg.object_name

            # Find all existing Strawberry folders
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            existing_dirs = [d for d in os.listdir(save_dir) if d.startswith(object_name)]
            if existing_dirs:
                # Sort numerically
                existing_dirs_sorted = sorted(existing_dirs, key=lambda x: int(x.split("_")[-1]))
                latest_dir = existing_dirs_sorted[-1]
                experiment_dir = os.path.join(save_dir, latest_dir)

                # Check if a recording already exists in the latest folder
                existing_files = [f for f in os.listdir(experiment_dir) if f.startswith("recording")]
                if existing_files:
                    # Create a new object folder since one recording already exists
                    next_idx = int(latest_dir.split("_")[-1]) + 1
                    experiment_dir = os.path.join(save_dir, f"{object_name}_{next_idx}")
                    os.makedirs(experiment_dir, exist_ok=True)
            else:
                # If no folder exists, create the first one
                experiment_dir = os.path.join(save_dir, f"{object_name}_{i}")
                os.makedirs(experiment_dir, exist_ok=True)
            filename = os.path.join(experiment_dir, filename)

            # Per-frame keys mirror the lists declared in __init__'s
            # self.recordings — everything except "metadata", which is a
            # single dict built above, not one entry per frame.
            frame_keys = [
                k for k in [
                    "threed_object", "timestamps", "robot_poses", "robot_joint_states",
                    "gripper_widths", "digit_right_frames", "digit_left_frames",
                    "orbbec_color_images", "orbbec_depth_data",
                    "rsD435_color_images", "rsD405_color_images",
                    "rsD435_depth_data", "rsD405_depth_data",
                    "rsD435_depth_scale", "rsD405_depth_scale",
                    "active_camera", "segmentation_masks", "segmentation_points",
                ]
                if k in self.recordings
            ]

            # Image/depth fields legitimately mix None (frame not captured that
            # step, e.g. during force mode) with ndarrays of real frames. Left to
            # its own inference, np.savez raises "inhomogeneous shape" on that mix
            # (numpy starts inferring a numeric sub-array shape from the ndarrays,
            # then chokes on None). Build these explicitly as object arrays instead.
            object_dtype_keys = [
                "orbbec_color_images", "orbbec_depth_data",
                "rsD435_color_images", "rsD435_depth_data",
                "rsD405_color_images", "rsD405_depth_data",
            ] + [f"digit_{side}_frames" for side in self.digit_sensors]

            # Must still end in ".npz" — np.savez_compressed appends that
            # suffix itself when it's missing, e.g. "x.npz.tmp" would silently
            # become "x.npz.tmp.npz" and break the os.replace calls below.
            assert filename.endswith(".npz")
            n_frames = len(self.recordings.get("timestamps", []))
            chunk_size = max(1, int(self.cfg.get("recording_chunk_size", 200)))
            metadata = self.recordings["metadata"]

            print(
                f"Saving {n_frames} frames to {filename} — writing in chunks of "
                f"{chunk_size} frames, then merging; do not force-kill, it is not stuck."
            )
            save_start = time.time()

            if n_frames == 0:
                # Nothing per-frame to chunk — write the metadata-only file directly.
                tmp_filename = filename[: -len(".npz")] + ".tmp.npz"
                try:
                    np.savez_compressed(tmp_filename, metadata=np.array(metadata, dtype=object))
                    os.replace(tmp_filename, filename)
                except BaseException:
                    try:
                        os.remove(tmp_filename)
                    except OSError:
                        pass
                    raise
            else:
                # Write frames out in bounded-size chunks, freeing each chunk's
                # data from self.recordings as soon as it's safely on disk.
                # Holding the entire session's raw frames in memory at once (the
                # old single-shot np.savez_compressed call) is what let a
                # multi-thousand-frame session get killed mid-write with no
                # chance for a Python-level except block to ever run, orphaning
                # a truncated .tmp.npz. Each chunk still goes through its own
                # temp-file/atomic-rename so a crash mid-chunk only costs that
                # one chunk, not the whole session.
                chunk_paths: List[str] = []
                base = filename[: -len(".npz")]
                n_chunks = -(-n_frames // chunk_size)  # ceil div
                for chunk_idx in range(n_chunks):
                    end = min(chunk_size, len(self.recordings["timestamps"]))
                    chunk_to_save = {}
                    for key in frame_keys:
                        sl = self.recordings[key][:end]
                        if key in object_dtype_keys:
                            sl = np.array(sl, dtype=object)
                        chunk_to_save[key] = sl

                    chunk_path = f"{base}_chunk{chunk_idx:04d}.npz"
                    tmp_chunk_path = chunk_path[: -len(".npz")] + ".tmp.npz"
                    try:
                        np.savez_compressed(tmp_chunk_path, **chunk_to_save)
                        os.replace(tmp_chunk_path, chunk_path)
                    except BaseException:
                        try:
                            os.remove(tmp_chunk_path)
                        except OSError:
                            pass
                        raise
                    chunk_paths.append(chunk_path)

                    del chunk_to_save
                    for key in frame_keys:
                        del self.recordings[key][:end]

                    print(
                        f"  chunk {chunk_idx + 1}/{n_chunks} written "
                        f"({end} frames, {time.time() - save_start:.1f}s elapsed)"
                    )

                # Merge chunks into the single final .npz that downstream
                # tooling (e.g. discover_interactive_controller) expects, one
                # array key at a time so peak memory during merge is bounded
                # by one key's full-session size rather than every key's at
                # once. Chunks are only deleted after the merged file's
                # atomic rename succeeds — if the merge itself dies mid-way,
                # every chunk is still intact on disk (self.recordings has
                # already been drained by this point, so recovery means
                # re-running _merge_recording_chunks directly against the
                # surviving chunk_paths, not calling save_recordings again).
                self._merge_recording_chunks(chunk_paths, filename, metadata)

            print(f"Recordings saved to {filename} ({time.time() - save_start:.1f}s)")
            try:
                if "force_logs" in self.recordings:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    base, _ = os.path.splitext(filename)
                    print(" Saving force logs JSON...", base)
                    json_path = f"{base}_force_logs_{timestamp}.json"

                    with open(json_path, "w") as f:
                        json.dump(self.recordings["force_logs"], f, indent=4, allow_nan=True)

                    print(f" Force logs JSON saved beside npz → {json_path}")
                else:
                    print(" No force logs found, skipping JSON save.")
            except Exception as e:
                print(f" Error saving force logs JSON: {e}")


        except Exception as e:
            print(f"Error saving recordings: {e}")

    def _signal_handler(self, sig, frame):
        """Handle Ctrl+C signal."""
        if self._shutting_down:
            # Already unwinding via the first Ctrl+C's SystemExit, possibly
            # inside save_recordings()'s np.savez_compressed() call, which
            # writes straight to the destination file with no temp+rename —
            # exiting again here would truncate it mid-write. Let the first
            # shutdown finish instead of racing a second one.
            print("\nAlready shutting down — please wait for cleanup to finish...")
            return
        self._shutting_down = True
        print("\nCtrl+C detected! Shutting down...")
        self.running = False
        # self.cleanup()
        sys.exit(0)

    def cleanup(self):
        """Clean up resources."""
        print("Performing cleanup...")

        # Stop the force controller thread (and its Sparsh worker process)
        # before anything else — it reads from self.digit_sensors on every
        # step, so disconnecting sensors first makes it spin on exceptions
        # forever instead of exiting.
        self._force_stop_event.set()
        if self._force_thread is not None:
            self._force_thread.join(timeout=5.0)
            if self._force_thread.is_alive():
                print("Warning: force controller thread did not stop within timeout")
            self._force_thread = None
        if self.force_controller is not None:
            try:
                self.force_controller.close()
            except Exception as e:
                print(f"Error closing force controller: {e}")

        # Enable guiding mode for safety
        if self.robot:
            try:
                self.robot.call("set_guiding_mode", True)
            except Exception as e:
                print(f"Error enabling guiding mode: {e}")

        # Clean up Orbbec pipeline
        if self.enable_orbbec and self.orbbec_camera:
            self.orbbec_camera.stop_stream()

        # Clean up RealSense cameras
        for rs_camera in self.realsense_cameras.values():
            try:
                rs_camera.stop_stream()
            except Exception:
                pass

        # Close OpenCV windows
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        # Save recordings if enabled
        if self.enable_recording:
            self.save_recordings()

        # Disconnect digit sensors
        for digit in self.digit_sensors.values():
            try:
                digit.disconnect()
            except Exception:
                pass
        print("Cleanup complete")


def main():
    """Main entry point with example usage."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    cfg = OmegaConf.load("collection/cfg/interactive_controller_cfg.yaml")
    controller = RobotInteractiveController(cfg=cfg)
    sparsh_cfg = OmegaConf.load("touch/force/sparsh/cfg/sparsh_checkpoints.yaml")
    controller.run(sparsh_cfg)


if __name__ == "__main__":
    main()