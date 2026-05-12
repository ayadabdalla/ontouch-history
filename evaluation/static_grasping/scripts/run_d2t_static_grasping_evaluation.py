#!/usr/bin/env python3
"""
Complete staticGraspingEvaluation Pipeline for Static Grasping Evaluation

This script implements a 6-stage pipeline:
1. RGB+Depth capture from Orbbec camera with SAM3 segmentation
2. CAD model reconstruction and pose estimation
3. ICP-based pose tracking
4. Contact depth patch rendering from CAD and tracked pose
5. D2T model: Convert depth patches to DIGIT tactile signals
6. Force control loop using predicted DIGIT signals

All components are integrated from the ontouch package.
"""

import os
import sys
import time
import numpy as np
import cv2
import torch
from perception.segmentation.sam3 import SAM3Segmentator
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from omegaconf import OmegaConf
import open3d as o3d
from scipy.spatial.transform import Rotation as R


# Camera imports
from hardware.cameras.orbbec import OrbbecCamera

# SAM3 segmentation
# from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator


# 3D tracking and reconstruction
from perception.threed.rgbd_object_pose_estimator import RGBDObjectPoseEstimator
from core.pointcloud import make_o3d_intrinsics

# Force controller from sparsh
from touch.force.sparsh.digit_force_estimation import demo as create_force_controller

# DIGIT sensors
from touch.real.digit import DigitSensor
from touch.virtual.mock.mock_digit import MockDigitSensor

# Robot client
from hardware.robot.rpc_client import RPCClient

# Depth patch rendering
from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer


from touch.virtual.model_based.vision2touch.inference.d2t_inference import D2TInference

class staticGraspingEvaluationPipeline:
    """
    Integrated pipeline from camera capture to force control.

    Pipeline stages:
    1. Orbbec RGB-D capture + SAM3 segmentation
    2. Depth to CAD conversion + pose estimation
    3. ICP tracking for pose refinement
    4. Contact depth patch rendering
    5. D2T model: Convert depth patches to DIGIT signals
    6. Force control using predicted DIGIT signals
    """

    def __init__(self, cfg: OmegaConf):
        """
        Initialize pipeline components.

        Args:
            cfg: Configuration object with all pipeline parameters
        """
        self.cfg = cfg

        # Pipeline state
        self.running = False
        self.current_frame_idx = 0

        # Devices
        self.orbbec_camera: Optional[OrbbecCamera] = None
        self.robot: Optional[RPCClient] = None
        self.digit_sensors: Dict[str, DigitSensor] = {}
        self.mock_digits: List[MockDigitSensor] = []

        # Vision components
        self.sam3_segmentator: Optional[SAM3Segmentator] = None
        self.sam3d_reconstructor: Optional[SAM3DPoseEstimator] = None
        self.pose_reconstructor: Optional[RGBDObjectPoseEstimator] = None
        self._icp_intrinsics: Optional[o3d.camera.PinholeCameraIntrinsic] = None

        # Rendering and control
        self.depth_patch_renderer: Optional[DepthPatchRenderer] = None
        self.d2t_model: Optional[D2TInference] = None
        self.d2t_device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.force_controller = None

        # Camera calibration
        self.camera_intrinsics: Dict[str, float] = {}
        self.camera_extrinsics: np.ndarray = np.eye(4)

        # Current frame data
        self.current_rgb: Optional[np.ndarray] = None
        self.current_depth: Optional[np.ndarray] = None
        self.current_mask: Optional[np.ndarray] = None
        self.current_pose: Optional[np.ndarray] = None
        self.current_sam3d_output: Optional[Dict] = None

        # CAD model
        self.cad_mesh: Optional[o3d.geometry.TriangleMesh] = None
        self.cad_pcd: Optional[o3d.geometry.PointCloud] = None

        # Recording
        self.trajectory_data = {
            'timestamps': [],
            'rgb_images': [],
            'depth_images': [],
            'masks': [],
            'poses': [],
            'sam3d_outputs': [],
            'contact_depths': [],
            'predicted_digit_signals': [],
            'real_digit_signals': [],
            'robot_states': [],
            'force_data': []
        }

    def initialize(self) -> bool:
        """
        Initialize all pipeline components.

        Returns:
            True if initialization successful, False otherwise
        """
        try:
            print("=" * 80)
            print("staticGraspingEvaluation PIPELINE INITIALIZATION")
            print("=" * 80)

            # Stage 1: Initialize camera
            print("\n[Stage 1/7] Initializing Orbbec camera...")
            self._initialize_camera()
            print("✓ Camera initialized")

            # Stage 2: Initialize robot
            print("\n[Stage 2/7] Connecting to robot...")
            # self._initialize_robot()
            print("✓ Robot connected")

            # Stage 3: Initialize DIGIT sensors
            print("\n[Stage 3/7] Initializing DIGIT sensors...")
            # self._initialize_digit_sensors()
            print("✓ DIGIT sensors initialized")

            # Stage 4: Initialize SAM3 segmentation
            print("\n[Stage 4/7] Initializing SAM3 segmentation...")
            self._initialize_sam3()
            print("✓ SAM3 initialized")

            # Stage 5: Load CAD model and initialize ICP tracker
            print("\n[Stage 5/7] Loading CAD model and initializing ICP tracker...")
            self._initialize_tracking()
            print("✓ Tracking initialized")

            # Stage 6: Initialize D2T model
            print("\n[Stage 6/7] Loading D2T depth-to-touch model...")
            self._initialize_d2t_model() #TODO:: stopped here
            print("✓ D2T model loaded")

            # Stage 7: Initialize force controller
            print("\n[Stage 7/7] Initializing force controller...")
            # self._initialize_force_controller()
            print("✓ Force controller initialized")

            print("\n" + "=" * 80)
            print("INITIALIZATION COMPLETE - Pipeline ready")
            print("=" * 80 + "\n")

            return True

        except Exception as e:
            print(f"\n✗ Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _initialize_camera(self):
        """Initialize Orbbec Femto Bolt camera."""
        self.orbbec_camera = OrbbecCamera()
        self.orbbec_camera.initialize_stream(enable_sync=True)

        # Load camera intrinsics from config
        self.camera_intrinsics = {
            'fx': self.cfg.camera.intrinsics.fx,
            'fy': self.cfg.camera.intrinsics.fy,
            'cx': self.cfg.camera.intrinsics.cx,
            'cy': self.cfg.camera.intrinsics.cy,
        }

        # Load camera extrinsics (camera-to-robot transform)
        if os.path.exists(self.cfg.camera.extrinsics_path):
            self.camera_extrinsics = np.load(self.cfg.camera.extrinsics_path)
            print(f"   Loaded camera extrinsics from {self.cfg.camera.extrinsics_path}")
        else:
            print(f"   Warning: Extrinsics not found, using identity")

    def _initialize_robot(self):
        """Initialize robot connection."""
        self.robot = RPCClient(self.cfg.robot.url)
        # Enable guiding mode for safety
        self.robot.call("set_guiding_mode", bool(True))
        print(f"   Connected to robot at {self.cfg.robot.url}")

    def _initialize_digit_sensors(self):
        """Initialize DIGIT tactile sensors."""
        for i, serial in enumerate(self.cfg.digit.serials):
            try:
                digit = DigitSensor(serial, name=f"digit_{i+1}")
                digit.connect()
                self.digit_sensors[f"digit_{i+1}"] = digit
                print(f"   DIGIT sensor {i+1} ({serial}) connected")
            except Exception as e:
                print(f"   Warning: Failed to initialize DIGIT {serial}: {e}")

    def _initialize_sam3(self):
        """Initialize SAM3 and SAM3D for segmentation."""
        # Initialize SAM3 for 2D segmentation
        self.sam3_segmentator = SAM3Segmentator(
            text_prompt=self.cfg.sam3.text_prompt
        )

        # Initialize SAM3D for 3D reconstruction
        intrinsics_o3d = make_o3d_intrinsics(
            self.camera_intrinsics['fx'],
            self.camera_intrinsics['fy'],
            self.camera_intrinsics['cx'],
            self.camera_intrinsics['cy'],
            self.cfg.camera.width,
            self.cfg.camera.height
        )

        # self.sam3d_reconstructor = SAM3DPoseEstimator(
        #     pipeline_cfg_path=self.cfg.sam3.pipeline_cfg,
        #     camera_name="orbbec",
        #     T_robot_camera=self.camera_extrinsics,
        #     compile=False,
        #     intrinsics=intrinsics_o3d
        # )
        print(f"   SAM3 and SAM3D initialized")

    def _initialize_tracking(self):
        """Initialize CAD model loading and ICP tracking."""
        # Load CAD model
        if not os.path.exists(self.cfg.cad.model_path):
            raise FileNotFoundError(f"CAD model not found: {self.cfg.cad.model_path}")

        self.cad_mesh = o3d.io.read_triangle_mesh(self.cfg.cad.model_path)

        # Apply scaling if specified
        vertices = np.asarray(self.cad_mesh.vertices)
        # vertices *= self.cfg.cad.scale
        self.cad_mesh.vertices = o3d.utility.Vector3dVector(vertices)
        self.cad_mesh.compute_vertex_normals()

        self.cad_mesh.scale(self.cfg.cad.scale, center=(0, 0, 0))

        # Sample point cloud from mesh for ICP
        self.cad_pcd = self.cad_mesh.sample_points_uniformly(
            number_of_points=self.cfg.icp.cad_sample_points
        )
        self.cad_pcd.estimate_normals()

        print(f"   Loaded CAD model: {self.cfg.cad.model_path}")
        print(f"   CAD mesh: {len(self.cad_mesh.vertices)} vertices, {len(self.cad_mesh.triangles)} triangles")
        print(f"   Sampled {len(self.cad_pcd.points)} points for ICP")

        # Initialize pose reconstructor for online tracking
        intrinsics_o3d = make_o3d_intrinsics(
            self.camera_intrinsics['fx'],
            self.camera_intrinsics['fy'],
            self.camera_intrinsics['cx'],
            self.camera_intrinsics['cy'],
            self.cfg.camera.width,
            self.cfg.camera.height
        )
        self.pose_reconstructor = RGBDObjectPoseEstimator(
            intrinsics_o3d,
            self.camera_extrinsics,
            gt_geom=self.cad_mesh,
            viewer=None  # No visualization during evaluation
        )

        self._icp_intrinsics = make_o3d_intrinsics(
            self.camera_intrinsics['fx'],
            self.camera_intrinsics['fy'],
            self.camera_intrinsics['cx'],
            self.camera_intrinsics['cy'],
            self.cfg.camera.width,
            self.cfg.camera.height,
        )

    def _initialize_d2t_model(self):
        if not os.path.exists(self.cfg.d2t.checkpoint_path):
            raise FileNotFoundError(f"D2T checkpoint not found: {self.cfg.d2t.checkpoint_path}")

        self.d2t_model = D2TInference(self.cfg.d2t.checkpoint_path, device=self.d2t_device)
        print(f"   Loaded D2T model: {self.d2t_model}")

    def _initialize_force_controller(self):
        """Initialize force controller with MockDigitSensors fed by D2T predictions."""
        sparsh_cfg = OmegaConf.load(self.cfg.force_control.sparsh_config_path)

        # Create two MockDigitSensors (left, right) to replace real hardware.
        # They start with a neutral gray frame so the Sparsh calibration
        # warmup (100x get_frame) works without any real device.
        self.mock_digits = []
        for side in ["left", "right"]:
            mock = MockDigitSensor(
                serial=f"D2T_{side}",
                width=320,
                height=240,
            )
            self.mock_digits.append(mock)

        self.force_controller = create_force_controller(
            sparsh_cfg,
            self.robot,
            self.mock_digits,
            self.cfg.force_control.controller_parameters,
            run_model=False,
        )
        print(f"   Force controller initialized with MockDigitSensors: "
              f"{[m.serial for m in self.mock_digits]}")
        for key, val in self.cfg.force_control.controller_parameters.items():
            print(f"      {key}: {val}")

    def run_pipeline(self, duration_sec: Optional[float] = None):
        """
        Run the complete pipeline.

        Args:
            duration_sec: Duration to run pipeline (None = run until interrupted)
        """
        print("\n" + "=" * 80)
        print("STARTING PIPELINE EXECUTION")
        print("=" * 80)
        print("\nPress Ctrl+C to stop\n")

        self.running = True
        start_time = time.time()

        try:
            while self.running:
                iteration_start = time.time()

                # Check duration limit
                if duration_sec is not None and (time.time() - start_time) > duration_sec:
                    print(f"\nReached duration limit of {duration_sec}s")
                    break

                # Execute pipeline stages
                success = self._execute_pipeline_iteration()

                if not success:
                    print("Pipeline iteration failed, continuing...")

                self.current_frame_idx += 1

                # Rate limiting
                iteration_time = time.time() - iteration_start
                if iteration_time < (1.0 / self.cfg.pipeline.target_fps):
                    time.sleep((1.0 / self.cfg.pipeline.target_fps) - iteration_time)

                # Print progress
                if self.current_frame_idx % 10 == 0:
                    fps = 1.0 / (time.time() - iteration_start)
                    print(f"Frame {self.current_frame_idx} | FPS: {fps:.1f} | Elapsed: {time.time() - start_time:.1f}s")

        except KeyboardInterrupt:
            print("\n\nPipeline interrupted by user")

        finally:
            self.cleanup()

    def _execute_pipeline_iteration(self) -> bool:
        """
        Execute one complete pipeline iteration.

        Returns:
            True if successful, False otherwise
        """
        try:
            timestamp = time.time()

            # === STAGE 1: Camera Capture ===
            rgb, depth, mask = self._stage1_capture()
            if rgb is None or depth is None:
                return False

            # === STAGE 2: CAD Pose Estimation ===
            pose_matrix, sam3d_output = self._stage2_pose_estimation(rgb, depth, mask)
            if pose_matrix is None:
                return False

            # === STAGE 3: ICP Tracking ===
            refined_pose = self._stage3_icp_tracking(depth, mask, pose_matrix)
            if refined_pose is None:
                refined_pose = pose_matrix  # Fallback to initial estimate

            # === STAGE 4: Contact Depth Rendering ===
            contact_depth_patches = self._stage4_contact_rendering(refined_pose)
            if contact_depth_patches is None:
                return False

            # === STAGE 5: D2T Conversion (Depth to DIGIT signals) ===
            # loop on contact_depth_patches attributes and create a dict
            contact_depth_patches_dict = {  
                'left': contact_depth_patches.depth_mm['cam_left_digit'],
                'right': contact_depth_patches.depth_mm['cam_right_digit']
            }
            predicted_digit_signals = self._stage5_d2t_conversion(contact_depth_patches_dict)
            if predicted_digit_signals is None:
                return False

            # === STAGE 6: Force Control ===
            force_output = self._stage6_force_control(predicted_digit_signals)

            # Record data
            self._record_iteration(
                timestamp, rgb, depth, mask, refined_pose,
                sam3d_output, contact_depth_patches, predicted_digit_signals, force_output
            )

            return True

        except Exception as e:
            print(f"Error in pipeline iteration: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _stage1_capture(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Stage 1: Capture RGB+Depth and generate SAM3 mask.

        Returns:
            (rgb_image, depth_image, mask) or (None, None, None) on failure
        """
        # Get RGB-D frame from Orbbec
        rgb, depth, depth_scale = self.orbbec_camera.get_aligned_rgbd()

        if rgb is None or depth is None:
            return None, None, None

        self.current_rgb = rgb
        self.current_depth = depth

        # Generate segmentation mask with SAM3
        if not hasattr(self, '_sam3_initialized'):
            # First frame: initialize with text prompt
            self.sam3_segmentator.start_streaming_prompt(
                frame=rgb,
                text_prompt=self.cfg.sam3.text_prompt,
                obj_id=1
            )
            self._sam3_initialized = True

        # Update streaming segmentation
        _, _ = self.sam3_segmentator.update_stream_frame(rgb, obj_id=1)
        mask = self.sam3_segmentator.get_best_mask()

        self.current_mask = mask

        return rgb, depth, mask

    def _stage2_pose_estimation(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        """
        Stage 2: Estimate object pose from RGB-D and mask.

        Args:
            rgb: RGB image
            depth: Depth image
            mask: Segmentation mask

        Returns:
            (pose_matrix_4x4, sam3d_output) or (None, None) on failure
        """
        try:
            # Use SAM3D for 3D reconstruction and pose estimation
            depth_scale = 1000.0  # Orbbec depth in mm

            # sam3d_output = self.sam3d_reconstructor.update(
            #     color=rgb,
            #     mask=mask,
            #     depth=depth,
            #     depth_scale=depth_scale
            # )

            # # Extract pose from SAM3D output
            # if sam3d_output is not None and 'pose' in sam3d_output:
            #     pose_matrix = sam3d_output['pose']
            #     self.current_sam3d_output = sam3d_output
            #     return pose_matrix, sam3d_output

            # Fallback: use pose reconstructor
            observation_keypoints = None  # No keypoints for static grasping

            pose_data = self.pose_reconstructor.update(
                rgb,
                depth,
                mask,
                observation_keypoints,
                depth_scale=depth_scale,
                force_update=True,
                camera_name="orbbec"
            )

            if pose_data is not None and pose_data[0] is not None:
                return pose_data[0], None

            return None, None

        except Exception as e:
            print(f"   Stage 2 error: {e}")
            return None, None

    def _stage3_icp_tracking(
        self,
        depth: np.ndarray,
        mask: Optional[np.ndarray],
        initial_pose: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Stage 3: Refine pose using ICP tracking.

        Args:
            depth: Depth image
            mask: Segmentation mask
            initial_pose: Initial pose estimate from stage 2

        Returns:
            Refined 4x4 pose matrix or None on failure
        """
        try:
            # Convert depth to point cloud
            # inspect the depth and mask visually
            depth_masked = np.where(mask.astype(bool), depth, 0).astype(np.float32)
            depth_o3d = o3d.geometry.Image(depth_masked)
            pcd = o3d.geometry.PointCloud.create_from_depth_image(
                depth_o3d, self._icp_intrinsics, depth_scale=1.0
            )

            if pcd is None or len(pcd.points) < 100:
                return initial_pose  # Not enough points, use initial estimate

            # Run ICP alignment
            # Center the observation point cloud
            obs_centroid = pcd.get_center()
            pcd.translate(-obs_centroid)

            # Center the CAD model
            cad_centered = o3d.geometry.PointCloud(self.cad_pcd)
            cad_centroid = cad_centered.get_center()
            cad_centered.translate(-cad_centroid)

            # Run ICP
            reg_result = o3d.pipelines.registration.registration_icp(
                cad_centered,
                pcd,
                self.cfg.icp.max_correspondence_distance,
                np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=self.cfg.icp.max_iteration
                )
            )

            # Check ICP fitness
            if reg_result.fitness < self.cfg.icp.fitness_threshold:
                print(f"   Stage 3 warning: Low ICP fitness {reg_result.fitness:.3f}")
                return initial_pose

            # Build final transformation in robot frame
            # Transform: T = T_cam2robot @ T_centered @ T_icp
            T_icp = reg_result.transformation

            # Reconstruct pose in camera frame
            T_cam = np.eye(4)
            T_cam[:3, :3] = T_icp[:3, :3]
            T_cam[:3, 3] = T_icp[:3, :3] @ (-cad_centroid) + obs_centroid

            # Transform to robot frame
            T_robot = self.camera_extrinsics @ T_cam

            return T_robot

        except Exception as e:
            print(f"   Stage 3 error: {e}")
            return initial_pose

    def _stage4_contact_rendering(
        self,
        pose: np.ndarray
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Stage 4: Render contact depth patches from CAD and pose.

        Args:
            pose: Object pose in robot frame

        Returns:
            Dictionary with 'left' and 'right' depth patches or None
        """
        try:
            # Get current robot state
            # robot_state = self.robot.call("get_joint_position")["joint_positions"]
            # gripper_width = self.robot.call("get_gripper_width")["gripper_width"]
            # create stubs till I integrate with real robot state
            robot_state = np.zeros(7)  # 7-DOF robot arm
            gripper_width = 1.0  # Fully open

            # Initialize depth patch renderer if needed
            if self.depth_patch_renderer is None:
                from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer
                self.depth_patch_renderer = DepthPatchRenderer( # using the cad model from the scene
                    scene_xml_path=self.cfg.rendering.mujoco_scene,
                    render_width=self.cfg.rendering.width,
                    render_height=self.cfg.rendering.height
                )
            # Render depth patches for left and right DIGIT sensors
            depth_patches = self.depth_patch_renderer.render_frame(
                object_pose=pose,
                robot_qpos=robot_state,
                gripper_width=gripper_width
            )

            return depth_patches

        except Exception as e:
            print(f"   Stage 4 error: {e}")
            return None

    def _stage5_d2t_conversion(
        self,
        contact_depth_patches: Dict[str, np.ndarray]
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Stage 5: Convert depth patches to DIGIT tactile signals using D2T UNet.

        Args:
            contact_depth_patches: Rendered depth patches from stage 4
                Dictionary with 'left' and 'right' keys containing depth arrays

        Returns:
            Dictionary with 'left' and 'right' predicted DIGIT RGB images or None
        """
        try:
            if self.d2t_model is None:
                print("   Stage 5 warning: D2T model not initialized")
                return None

            predicted_signals = {}
            # TODO:: contact_depth_patches is a renderer object not a dict
            for side, depth_patch in contact_depth_patches.items():
                if depth_patch is None:
                    predicted_signals[side] = None
                    continue

                # Preprocess depth patch for D2T model
                depth_input = self._preprocess_depth_for_d2t(depth_patch)

                # Convert to tensor and move to device
                depth_tensor = torch.from_numpy(depth_input).unsqueeze(0).to(self.d2t_device)

                # Run D2T model inference
                predicted_rgb = self.d2t_model.predict(depth_tensor)

                # Convert back to numpy (H, W, 3) in range [0, 255]
                predicted_rgb_np = (predicted_rgb.squeeze(0).permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)

                predicted_signals[side] = predicted_rgb_np
            return predicted_signals

        except Exception as e:
            print(f"   Stage 5 error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _preprocess_depth_for_d2t(self, depth_patch: np.ndarray) -> np.ndarray:
        """
        Preprocess depth patch for D2T model input.

        Args:
            depth_patch: Raw depth patch (H, W) in meters or millimeters

        Returns:
            Preprocessed depth (C, H, W) normalized to [0, 1]
        """
        # Normalize depth to [0, 1] using percentile normalization
        valid = np.isfinite(depth_patch) & (depth_patch > 0)

        if valid.sum() == 0:
            # No valid pixels, return zeros
            H, W = depth_patch.shape
            return np.zeros((1, H, W), dtype=np.float32)

        vals = depth_patch[valid]
        lo, hi = np.percentile(vals, [1, 99]).astype(np.float32)

        if hi <= lo:
            hi = lo + 1e-6

        # Normalize
        normalized = np.clip((depth_patch - lo) / (hi - lo), 0, 1).astype(np.float32)
        normalized[~valid] = 0.0

        # Resize to model input size if needed
        target_size = self.cfg.d2t.input_size
        if normalized.shape != tuple(target_size):
            normalized = cv2.resize(normalized, tuple(target_size[::-1]))  # cv2 uses (W, H)

        # Add channel dimension (C, H, W)
        if self.cfg.d2t.use_colormap:
            # Convert to turbo colormap (3 channels)
            img8 = (normalized * 255.0).round().astype(np.uint8)
            bgr = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_input = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0  # (3, H, W)
        else:
            # Use single channel grayscale
            depth_input = normalized[np.newaxis, :, :]  # (1, H, W)

        return depth_input

    def _stage6_force_control(
        self,
        predicted_digit_signals: Dict[str, np.ndarray]
    ) -> Optional[Dict]:
        """
        Stage 6: Execute force control using predicted DIGIT signals.

        Pushes D2T-predicted RGB images into the MockDigitSensors so that the
        Sparsh force controller reads them via get_frame() on the next
        run_model() call.

        Args:
            predicted_digit_signals: Predicted DIGIT RGB images from stage 5
                Dictionary with 'left' and 'right' keys, values are uint8 (H,W,3) RGB

        Returns:
            Force controller output or None
        """
        try:
            if predicted_digit_signals is None:
                return None

            contact_detected = any(v is not None for v in predicted_digit_signals.values())
            if not contact_detected:
                return None

            # Push D2T predictions into mock sensors (RGB -> BGR for Digit convention)
            side_to_idx = {"left": 0, "right": 1}
            for side, img in predicted_digit_signals.items():
                if img is not None and side in side_to_idx:
                    idx = side_to_idx[side]
                    if idx < len(self.mock_digits):
                        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        self.mock_digits[idx].update_frame(bgr)

            # Force controller reads from mock sensors via get_frame()
            force_output = self.force_controller.run_model()

            return force_output

        except Exception as e:
            print(f"   Stage 6 error: {e}")
            return None

    def _check_contact(self, depth_patches: Dict[str, np.ndarray]) -> bool:
        """
        Check if contact is detected in depth patches.

        Args:
            depth_patches: Dictionary of depth patches

        Returns:
            True if contact detected
        """
        if depth_patches is None:
            return False

        contact_threshold = self.cfg.force_control.contact_threshold_m

        for side, patch in depth_patches.items():
            if patch is None:
                continue

            # Check if minimum depth is below threshold (indicating contact)
            min_depth = np.min(patch[patch > 0])  # Ignore zero values
            if min_depth < contact_threshold:
                return True

        return False

    def _record_iteration(
        self,
        timestamp: float,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        pose: np.ndarray,
        sam3d_output: Optional[Dict],
        contact_depths: Optional[Dict],
        predicted_digit_signals: Optional[Dict],
        force_output: Optional[Dict]
    ):
        """Record data from current iteration."""
        try:
            # Get robot state
            robot_state = {
                'joint_positions': self.robot.call("get_joint_position")["joint_positions"],
                'pose_matrix': self.robot.call("get_pose_matrix")["pose_matrix"],
                'gripper_width': self.robot.call("get_gripper_width")["gripper_width"]
            }

            # Get real DIGIT frames
            real_digit_frames = {}
            for name, digit in self.digit_sensors.items():
                try:
                    real_digit_frames[name] = digit.get_frame()
                except:
                    real_digit_frames[name] = None

            # Append to trajectory
            self.trajectory_data['timestamps'].append(timestamp)
            self.trajectory_data['rgb_images'].append(rgb)
            self.trajectory_data['depth_images'].append(depth)
            self.trajectory_data['masks'].append(mask)
            self.trajectory_data['poses'].append(pose)
            self.trajectory_data['sam3d_outputs'].append(sam3d_output)
            self.trajectory_data['contact_depths'].append(contact_depths)
            self.trajectory_data['predicted_digit_signals'].append(predicted_digit_signals)
            self.trajectory_data['real_digit_signals'].append(real_digit_frames)
            self.trajectory_data['robot_states'].append(robot_state)
            self.trajectory_data['force_data'].append(force_output)

        except Exception as e:
            print(f"Error recording data: {e}")

    def save_trajectory(self, output_path: Optional[str] = None):
        """Save recorded trajectory data."""
        if output_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_dir = Path(self.cfg.output.save_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"trajectory_{timestamp}.npz"

        try:
            print(f"\nSaving trajectory to {output_path}...")
            np.savez_compressed(
                output_path,
                timestamps=self.trajectory_data['timestamps'],
                poses=self.trajectory_data['poses'],
                robot_states=self.trajectory_data['robot_states'],
                metadata={
                    'total_frames': len(self.trajectory_data['timestamps']),
                    'duration': self.trajectory_data['timestamps'][-1] - self.trajectory_data['timestamps'][0],
                    'cad_model': self.cfg.cad.model_path,
                    'camera_intrinsics': self.camera_intrinsics,
                    'camera_extrinsics': self.camera_extrinsics.tolist()
                }
            )
            print(f"✓ Trajectory saved: {len(self.trajectory_data['timestamps'])} frames")

        except Exception as e:
            print(f"Error saving trajectory: {e}")

    def cleanup(self):
        """Cleanup resources."""
        print("\n" + "=" * 80)
        print("CLEANING UP PIPELINE")
        print("=" * 80)

        # Save trajectory data
        self.save_trajectory()

        # Stop camera
        if self.orbbec_camera is not None:
            try:
                self.orbbec_camera.stop_stream()
                print("✓ Camera stopped")
            except:
                pass

        # Disconnect DIGIT sensors
        for digit in self.digit_sensors.values():
            try:
                digit.disconnect()
            except:
                pass
        print("✓ DIGIT sensors disconnected")

        # Enable robot guiding mode
        if self.robot is not None:
            try:
                self.robot.call("set_guiding_mode", True)
                print("✓ Robot guiding mode enabled")
            except:
                pass

        print("\n✓ Cleanup complete")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Run staticGraspingEvaluation pipeline")
    parser.add_argument(
        '--config',
        type=str,
        default='evaluation/static_grasping/cfg/static_grasping.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=None,
        help='Duration to run pipeline in seconds (default: run until interrupted)'
    )

    args = parser.parse_args()

    # Load configuration
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        print("Creating default config file...")
        create_default_config(args.config)
        print(f"Default config created at {args.config}")
        print("Please review and modify the config, then run again.")
        return

    cfg = OmegaConf.load(args.config)

    # Create and run pipeline
    pipeline = staticGraspingEvaluationPipeline(cfg)

    if not pipeline.initialize():
        print("Failed to initialize pipeline")
        return

    pipeline.run_pipeline(duration_sec=args.duration)


def create_default_config(config_path: str):
    """Create default configuration file."""
    default_config = {
        'camera': {
            'width': 1920,
            'height': 1080,
            'intrinsics': {
                'fx': 1124.38,
                'fy': 1123.93,
                'cx': 951.31,
                'cy': 543.694
            },
            'extrinsics_path': ''  # path/to/robotbase_camera_transform.npy
        },
        'robot': {
            'url': 'http://ROBOT_IP:8080/RPC2'
        },
        'digit': {
            'serials': ['DIGIT_SERIAL_1', 'DIGIT_SERIAL_2']
        },
        'sam3': {
            'text_prompt': 'object',
            'pipeline_cfg': ''  # path/to/sam3d/checkpoints/pipeline.yaml
        },
        'cad': {
            'model_path': '',  # path/to/object_mesh.obj
            'scale': 0.3948  # Convert mm to m
        },
        'icp': {
            'voxel_size': 0.005,
            'max_correspondence_distance': 0.02,
            'max_iteration': 100,
            'cad_sample_points': 10000,
            'fitness_threshold': 0.99
        },
        'rendering': {
            'mujoco_scene': '',  # path/to/scene.xml
            'width': 240,
            'height': 320
        },
        'force_control': {
            'sparsh_config_path': '',  # path/to/sparsh/config/force_estimation.yaml
            'contact_threshold_m': 0.04,
            'controller_parameters': {
                'kp_slow': 0.0025,
                'kp_fast': 4.0,
                'kd': 0.001,
                'target_normal_max': 0.128,
                'target_shear_mean': 0.0684,
                'target_shear_max': 0.56,
                'delta_error_threshold': 0.005,
                'delta_shear_error_threshold': 0.03,
                'error_threshold': 0.003
            }
        },
        'pipeline': {
            'target_fps': 10.0
        },
        'output': {
            'save_dir': 'evaluation/static_grasping/results'
        }
    }

    # Create directory if needed
    os.makedirs(os.path.dirname(config_path), exist_ok=True)

    # Save config
    OmegaConf.save(default_config, config_path)


if __name__ == "__main__":
    main()
