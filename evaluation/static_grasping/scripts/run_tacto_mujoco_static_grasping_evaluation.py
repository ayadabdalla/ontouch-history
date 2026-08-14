#!/usr/bin/env python3
"""
Tacto-MuJoCo Static Grasping Evaluation Pipeline

This script implements a closed-loop pipeline where each iteration of the
Sparsh force controller executes:

1. Capture RGB-D from Orbbec camera + SAM3 segmentation
2. Retrieve object trajectory from the online 3D tracker (RGBDObjectPoseEstimator)
3. Insert the tracked strawberry pose into MuJoCo (Tacto scene)
4. Extract real robot trajectory and roll it out in MuJoCo
5. Render DIGIT tactile images using Tacto-MuJoCo
6. Feed the Tacto-rendered DIGIT images to the Sparsh force controller

Unlike the D2T pipeline, this replaces the depth-patch + UNet conversion with
direct Tacto tactile rendering from the MuJoCo physics simulation.

The Sparsh force controller normally requires physical DIGIT sensors connected
via USB. This pipeline mocks the DIGIT sensor interface using `MockDigitSensor`,
which serves Tacto-rendered images through the same `get_frame()` /
`get_frame()` API that the real `digit_interface.Digit` exposes. This allows
the entire Sparsh stack (MultiDemoForceField -> MultiDemoForceFieldData) to run
unmodified, reading simulated tactile images instead of hardware frames.

Requirements:
    - MuJoCo scene XML with FR3 robot, strawberry body (free joint), and
      touch_grid sensor sites on the DIGIT fingertips.
    - See `phantom_strawberry_scene.xml` as a base; ensure touch sites and
      sensor plugins are defined (see `_validate_scene` for details).
"""

import os
import sys
import time
import threading
import numpy as np
import cv2
import torch
import tacto
import mujoco as mj
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from omegaconf import OmegaConf
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot

# Camera imports
from hardware.cameras.orbbec import OrbbecCamera

# SAM3 segmentation
from perception.segmentation.sam3 import SAM3Segmentator

# 3D tracking and reconstruction
from perception.threed.rgbd_object_pose_estimator import RGBDObjectPoseEstimator
from core.pointcloud import make_o3d_intrinsics

# Force controller from sparsh
from touch.force.sparsh.digit_force_controller import demo as create_force_controller

# Robot client
from hardware.robot.franka_rpc_client import FrankaRPCClient

# Depth patch renderer utilities (for arm mapping / gripper helpers)
from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import choose_arm_mapping
from touch.virtual.model_based.vision2touch.depth_patch.gripper_renderer_utils import (
    find_gripper_actuator,
    detect_ctrl_range,
    width_to_ctrl,
)
from touch.virtual.model_based.vision2touch.depth_patch.object_renderer_utils import find_strawberry_body

# Mock DIGIT sensor for Tacto-backed simulation
from touch.virtual.mock.mock_digit import MockDigitSensor


class TactoMujocoEvaluationPipeline:
    """
    Closed-loop evaluation pipeline: online 3D tracking -> Tacto-MuJoCo
    tactile rendering -> Sparsh force control.

    Each call to `step()` performs one complete iteration through all stages
    and returns the force controller output.
    """

    def __init__(self, cfg: OmegaConf):
        self.cfg = cfg

        # Pipeline state
        self.running = False
        self.current_frame_idx = 0

        # Devices
        self.orbbec_camera: Optional[OrbbecCamera] = None
        self.robot: Optional[FrankaRPCClient] = None

        # Vision components
        self.sam3_segmentator: Optional[SAM3Segmentator] = None
        self.pose_reconstructor: Optional[RGBDObjectPoseEstimator] = None

        # MuJoCo + Tacto
        self.mj_model: Optional[mj.MjModel] = None
        self.mj_data: Optional[mj.MjData] = None
        self.tacto_sensor: Optional[tacto.Sensor] = None
        self.arm_idx: Optional[np.ndarray] = None
        self.arm_names: Optional[List[str]] = None
        self.act_id: Optional[int] = None
        self.ctrl_lo: float = 0.0
        self.ctrl_hi: float = 255.0
        self.strawberry_body_info = None

        # Mock DIGIT sensors (one per Tacto camera / touch site)
        self.mock_digits: List[MockDigitSensor] = []

        # Force controller
        self.force_controller = None

        # CAD model (for 3D tracker target)
        self.cad_mesh: Optional[o3d.geometry.TriangleMesh] = None

        # Camera calibration
        self.camera_intrinsics: Dict[str, float] = {}
        self.camera_extrinsics: np.ndarray = np.eye(4)

        # Recording
        self.trajectory_data = {
            "timestamps": [],
            "object_poses": [],
            "robot_joint_positions": [],
            "gripper_widths": [],
            "tacto_color_images": [],
            "tacto_depth_images": [],
            "force_outputs": [],
            "tracker_metrics": [],
        }

    # ------------------------------------------------------------------ #
    #                          INITIALIZATION                             #
    # ------------------------------------------------------------------ #

    def initialize(self) -> bool:
        try:
            print("=" * 80)
            print("TACTO-MUJOCO EVALUATION PIPELINE INITIALIZATION")
            print("=" * 80)

            print("\n[1/6] Initializing Orbbec camera...")
            self._initialize_camera()
            print("  Camera initialized")

            print("\n[2/6] Connecting to robot...")
            self._initialize_robot()
            print("  Robot connected")

            print("\n[3/6] Initializing SAM3 segmentation + 3D tracker...")
            self._initialize_tracking()
            print("  3D tracker initialized")

            print("\n[4/6] Loading MuJoCo scene + Tacto sensor...")
            self._initialize_mujoco_tacto()
            print("  MuJoCo + Tacto initialized")

            print("\n[5/6] Initializing Sparsh force controller...")
            self._initialize_force_controller()
            print("  Force controller initialized")

            print("\n[6/6] Validating pipeline...")
            self._validate_scene()
            print("  Validation passed")

            print("\n" + "=" * 80)
            print("INITIALIZATION COMPLETE")
            print("=" * 80 + "\n")
            return True

        except Exception as e:
            print(f"\n  Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _initialize_camera(self):
        self.orbbec_camera = OrbbecCamera()
        self.orbbec_camera.initialize_stream(enable_sync=True)

        self.camera_intrinsics = {
            "fx": self.cfg.camera.intrinsics.fx,
            "fy": self.cfg.camera.intrinsics.fy,
            "cx": self.cfg.camera.intrinsics.cx,
            "cy": self.cfg.camera.intrinsics.cy,
        }

        if os.path.exists(self.cfg.camera.extrinsics_path):
            self.camera_extrinsics = np.load(self.cfg.camera.extrinsics_path)
        else:
            print("   Warning: extrinsics not found, using identity")

    def _initialize_robot(self):
        self.robot = FrankaRPCClient(self.cfg.robot.url)
        self.robot.call("set_guiding_mode", bool(True))

    def _initialize_tracking(self):
        # SAM3 segmentator
        self.sam3_segmentator = SAM3Segmentator(
            text_prompt=self.cfg.sam3.text_prompt
        )

        # Load CAD mesh for ICP target
        if not os.path.exists(self.cfg.cad.model_path):
            raise FileNotFoundError(f"CAD model not found: {self.cfg.cad.model_path}")

        self.cad_mesh = o3d.io.read_triangle_mesh(self.cfg.cad.model_path)
        self.cad_mesh.compute_vertex_normals()

        # RGBDObjectPoseEstimator (wraps SingleObjectPoseTracker)
        intrinsics_o3d = make_o3d_intrinsics(
            self.camera_intrinsics["fx"],
            self.camera_intrinsics["fy"],
            self.camera_intrinsics["cx"],
            self.camera_intrinsics["cy"],
            self.cfg.camera.width,
            self.cfg.camera.height,
        )

        self.pose_reconstructor = RGBDObjectPoseEstimator(
            intrinsics_o3d,
            self.camera_extrinsics,
            gt_geom=self.cad_mesh,
            viewer=None,
        )

    def _initialize_mujoco_tacto(self):
        scene_xml = self.cfg.tacto_mujoco.scene_xml
        if not os.path.exists(scene_xml):
            raise FileNotFoundError(f"MuJoCo scene not found: {scene_xml}")

        # Load MuJoCo model
        self.mj_model = mj.MjModel.from_xml_path(scene_xml)
        self.mj_data = mj.MjData(self.mj_model)
        self.mj_model.opt.timestep = self.cfg.tacto_mujoco.get("timestep", 0.002)

        # Arm joint mapping (reuse depth_patch_renderer utilities)
        self.arm_idx, self.arm_names = choose_arm_mapping(self.mj_model)
        self.arm_act_idx = self._map_arm_actuators()

        # Gripper actuator
        self.act_id = find_gripper_actuator(self.mj_model)
        self._finger_qpos_adr = []
        if self.act_id is not None:
            self.ctrl_lo, self.ctrl_hi = detect_ctrl_range(self.mj_model, self.act_id)
            self._finger_qpos_adr = self._find_finger_qpos_adr()

        # Strawberry body handle
        self.strawberry_body_info = find_strawberry_body(self.mj_model)
        if self.strawberry_body_info is None:
            print("   Warning: no movable strawberry body found in scene")

        # Initialize Tacto sensor
        bg_path = self.cfg.tacto_mujoco.get("digit_background", None)
        bg = cv2.imread(bg_path) if bg_path and os.path.exists(bg_path) else None

        self.tacto_sensor = tacto.Sensor(
            width=self.cfg.tacto_mujoco.get("tacto_width", 120),
            height=self.cfg.tacto_mujoco.get("tacto_height", 160),
            background=bg,
            visualize_gui=self.cfg.tacto_mujoco.get("visualize_gui", False),
            show_depth=self.cfg.tacto_mujoco.get("show_depth", True),
            zrange=self.cfg.tacto_mujoco.get("zrange", 0.002),
        )

        # Add the strawberry body to Tacto (extracts mesh from MuJoCo)
        strawberry_body_name = self.cfg.tacto_mujoco.get(
            "strawberry_body_name", "Strawberry"
        )
        self.tacto_sensor.add_body_mujoco(
            strawberry_body_name, self.mj_model, self.mj_data
        )

        # Add the touch camera sites to Tacto
        for site_name in self.cfg.tacto_mujoco.touch_site_names:
            self.tacto_sensor.add_camera_mujoco(
                site_name, self.mj_model, self.mj_data
            )

        # Run initial forward pass
        mj.mj_forward(self.mj_model, self.mj_data)

        # Create one MockDigitSensor per touch site.
        # Render an initial "no-contact" Tacto frame so the mock sensors
        # have a realistic background image for the Sparsh calibration phase
        # (MultiDemoForceFieldData._init_digit_sensor calls get_frame 100x).
        init_colors, _ = self.tacto_sensor.render(self.mj_model, self.mj_data)

        num_sites = len(self.cfg.tacto_mujoco.touch_site_names)
        digit_serials = self.cfg.tacto_mujoco.get(
            "mock_digit_serials", [f"TACTO_{i}" for i in range(num_sites)]
        )
        for i in range(num_sites):
            mock = MockDigitSensor(
                serial=digit_serials[i] if i < len(digit_serials) else f"TACTO_{i}",
                width=320,
                height=240,
            )
            # Seed with the initial Tacto render (RGB -> BGR for Digit convention)
            if i < len(init_colors):
                bgr = cv2.cvtColor(init_colors[i], cv2.COLOR_RGB2BGR)
                mock.update_frame(bgr)
            self.mock_digits.append(mock)

        print(f"   Created {len(self.mock_digits)} MockDigitSensor(s): "
              f"{[m.serial for m in self.mock_digits]}")

    def _map_arm_actuators(self):
        """Actuator id driving each arm joint, or None where there is none."""
        qpos_to_act = {}
        for a in range(self.mj_model.nu):
            if self.mj_model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT:
                continue
            jid = int(self.mj_model.actuator_trnid[a, 0])
            qpos_to_act[int(self.mj_model.jnt_qposadr[jid])] = a
        return [qpos_to_act.get(int(adr)) for adr in self.arm_idx]

    def _find_finger_qpos_adr(self):
        """qpos addresses of the slide joints wrapped by the gripper tendon."""
        if self.mj_model.actuator_trntype[self.act_id] != mj.mjtTrn.mjTRN_TENDON:
            return []
        tid = int(self.mj_model.actuator_trnid[self.act_id, 0])
        adr, num = int(self.mj_model.tendon_adr[tid]), int(self.mj_model.tendon_num[tid])
        out = []
        for w in range(adr, adr + num):
            if self.mj_model.wrap_type[w] != mj.mjtWrap.mjWRAP_JOINT:
                continue
            j = int(self.mj_model.wrap_objid[w])
            if self.mj_model.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE:
                continue
            qadr = int(self.mj_model.jnt_qposadr[j])
            if qadr not in out:
                out.append(qadr)
        return out

    def _ctrl_to_travel(self, ctrl: float) -> float:
        """Position-servo setpoint (metres of finger travel) for a raw command."""
        gain = float(self.mj_model.actuator_gainprm[self.act_id][0])
        bias = float(self.mj_model.actuator_biasprm[self.act_id][1])
        if abs(bias) < 1e-12:
            return 0.0
        return ctrl * gain / -bias

    def _initialize_force_controller(self):
        sparsh_cfg = OmegaConf.load(self.cfg.force_control.sparsh_config_path)

        # Pass MockDigitSensors as the digit_sensors argument.
        # MultiDemoForceField -> MultiDemoForceFieldData will call
        # connect/set_intensity/set_resolution/set_fps/get_frame on
        # these mocks exactly as if they were real DigitSensor objects.
        self.force_controller = create_force_controller(
            sparsh_cfg,
            self.robot,
            self.mock_digits,
            self.cfg.force_control.controller_parameters,
            run_model=False,
        )

    def _validate_scene(self):
        """Check that the MuJoCo scene has required elements for Tacto."""
        for site_name in self.cfg.tacto_mujoco.touch_site_names:
            sid = mj.mj_name2id(
                self.mj_model, mj.mjtObj.mjOBJ_SITE, site_name
            )
            if sid < 0:
                raise ValueError(
                    f"Touch site '{site_name}' not found in MuJoCo scene. "
                    f"Add a <site name=\"{site_name}\" .../> element on the "
                    f"DIGIT fingertip body in your scene XML."
                )

    # ------------------------------------------------------------------ #
    #                         PIPELINE STAGES                             #
    # ------------------------------------------------------------------ #

    def _stage1_capture_and_segment(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Stage 1: Capture RGB-D from Orbbec and run SAM3 segmentation."""
        rgb, depth, _ = self.orbbec_camera.get_aligned_rgbd()
        if rgb is None or depth is None:
            return None, None, None

        # SAM3 streaming segmentation
        if not hasattr(self, "_sam3_initialized"):
            self.sam3_segmentator.start_streaming_prompt(
                frame=rgb,
                text_prompt=self.cfg.sam3.text_prompt,
                obj_id=1,
            )
            self._sam3_initialized = True

        self.sam3_segmentator.update_stream_frame(rgb, obj_id=1)
        mask = self.sam3_segmentator.get_best_mask()
        return rgb, depth, mask

    def _stage2_track_object(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], Dict]:
        """Stage 2: Retrieve object pose + trajectory from online 3D tracker."""
        pose, metrics = self.pose_reconstructor.update(
            rgb,
            depth,
            mask,
            object_observation_keypoints=None,
            depth_scale=1000.0,
            force_update=True,
            camera_name="orbbec",
        )
        return pose, metrics

    def _stage3_insert_object_in_mujoco(self, object_pose: np.ndarray) -> None:
        """Stage 3: Set the tracked strawberry pose in MuJoCo via qpos."""
        if self.strawberry_body_info is None:
            return

        # Extract position and quaternion from 4x4 pose
        position = object_pose[:3, 3]
        rotation = Rot.from_matrix(object_pose[:3, :3])
        quat_xyzw = rotation.as_quat()  # scipy: [x, y, z, w]
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

        mode, body_id, handle, name = self.strawberry_body_info

        if mode == "mocap":
            self.mj_data.mocap_pos[handle] = position
            self.mj_data.mocap_quat[handle] = quat_wxyz
        elif mode == "free":
            qadr = handle
            self.mj_data.qpos[qadr : qadr + 3] = position
            self.mj_data.qpos[qadr + 3 : qadr + 7] = quat_wxyz

    def _stage4_rollout_robot_trajectory(self) -> Tuple[np.ndarray, float]:
        """Stage 4: Read real robot state and replicate it in MuJoCo."""
        # Read real robot joint positions and gripper width
        joint_positions = np.array(
            self.robot.call("get_joint_position")["joint_positions"]
        )
        gripper_width = self.robot.call("get_gripper_width")["gripper_width"]

        # Set arm joint positions in MuJoCo. The arm actuators are position
        # servos whose ctrl defaults to zero, so any stepping below would drag
        # the arm towards the zero configuration and walk the DIGIT sites off
        # the commanded pose — park each setpoint on the commanded angle too.
        qpos = joint_positions.flatten()[:7]
        self.mj_data.qpos[self.arm_idx] = qpos
        for value, act in zip(qpos, self.arm_act_idx):
            if act is not None:
                self.mj_data.ctrl[act] = float(value)
        self.mj_data.qvel[:] = 0.0

        # Set gripper. Write the servo setpoint straight into the finger
        # joints: mj_forward computes actuator force but never integrates, and
        # sim_steps_per_frame steps (20 ms at the default timestep) is nowhere
        # near enough for the fingers to travel there, so a bare ctrl write
        # leaves them at their rest position.
        if self.act_id is not None:
            ctrl = width_to_ctrl(
                [gripper_width],
                self.ctrl_lo,
                self.ctrl_hi,
                self.cfg.tacto_mujoco.get("gripper_min_width_m", 0.0),
                self.cfg.tacto_mujoco.get("gripper_max_width_m", 0.08),
            )
            if ctrl is not None and len(ctrl) > 0:
                cmd = float(ctrl[0])
                self.mj_data.ctrl[self.act_id] = cmd
                travel = self._ctrl_to_travel(cmd)
                for adr in self._finger_qpos_adr:
                    self.mj_data.qpos[adr] = travel

        # Step MuJoCo forward to settle contacts
        mj.mj_forward(self.mj_model, self.mj_data)
        n_steps = self.cfg.tacto_mujoco.get("sim_steps_per_frame", 10)
        for _ in range(n_steps):
            mj.mj_step(self.mj_model, self.mj_data)

        return joint_positions, gripper_width

    def _stage5_render_tacto(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Stage 5: Render DIGIT tactile images using Tacto-MuJoCo and push
        them into the MockDigitSensors so Sparsh reads them on the next
        get_frame() call.
        """
        colors, depths = self.tacto_sensor.render(self.mj_model, self.mj_data)

        # Push each rendered image into the corresponding mock sensor.
        # Tacto returns RGB; MockDigitSensor / Sparsh expect BGR.
        for i, mock in enumerate(self.mock_digits):
            if i < len(colors):
                bgr = cv2.cvtColor(colors[i], cv2.COLOR_RGB2BGR)
                mock.update_frame(bgr)

        return colors, depths

    def _stage6_force_control(self) -> Optional[Dict]:
        """
        Stage 6: Run one iteration of the Sparsh force controller.

        The controller internally calls get_frame() on its DIGIT
        sensors — which are our MockDigitSensors already populated with
        the latest Tacto renders from stage 5.
        """
        if self.force_controller is None:
            return None

        force_output = self.force_controller.run_model()
        return force_output

    # ------------------------------------------------------------------ #
    #                         MAIN LOOP                                   #
    # ------------------------------------------------------------------ #

    def step(self) -> Dict:
        """
        Execute one complete pipeline iteration (all 6 stages).

        Returns a dict with all intermediate results for this iteration.
        """
        result = {
            "success": False,
            "timestamp": time.time(),
            "object_pose": None,
            "tracker_metrics": None,
            "joint_positions": None,
            "gripper_width": None,
            "tacto_colors": None,
            "tacto_depths": None,
            "force_output": None,
        }

        try:
            # Stage 1: capture + segment
            rgb, depth, mask = self._stage1_capture_and_segment()
            if rgb is None:
                print(f"  [Frame {self.current_frame_idx}] Camera capture failed")
                return result

            # Stage 2: online 3D tracking -> object pose
            object_pose, tracker_metrics = self._stage2_track_object(rgb, depth, mask)
            result["object_pose"] = object_pose
            result["tracker_metrics"] = tracker_metrics

            if object_pose is None or not tracker_metrics.get("success", False):
                print(f"  [Frame {self.current_frame_idx}] Tracking failed: "
                      f"fitness={tracker_metrics.get('fitness', 0):.3f}")
                return result

            # Stage 3: insert tracked strawberry into MuJoCo
            self._stage3_insert_object_in_mujoco(object_pose)

            # Stage 4: read real robot state -> roll out in MuJoCo
            joint_positions, gripper_width = self._stage4_rollout_robot_trajectory()
            result["joint_positions"] = joint_positions
            result["gripper_width"] = gripper_width

            # Stage 5: Tacto render DIGIT images
            tacto_colors, tacto_depths = self._stage5_render_tacto()
            result["tacto_colors"] = tacto_colors
            result["tacto_depths"] = tacto_depths

            # Stage 6: Sparsh force controller reads from the mock sensors
            force_output = self._stage6_force_control()
            result["force_output"] = force_output

            result["success"] = True
            self.current_frame_idx += 1

        except Exception as e:
            print(f"  Pipeline iteration error: {e}")
            import traceback
            traceback.print_exc()

        return result

    def run(self, duration_sec: Optional[float] = None):
        """Run the pipeline loop until interrupted or duration expires."""
        print("\n" + "=" * 80)
        print("STARTING TACTO-MUJOCO EVALUATION LOOP")
        print("Press Ctrl+C to stop")
        print("=" * 80 + "\n")

        self.running = True
        start_time = time.time()

        try:
            while self.running:
                iter_start = time.time()

                if duration_sec and (time.time() - start_time) > duration_sec:
                    print(f"\nDuration limit reached ({duration_sec}s)")
                    break

                result = self.step()

                # Record
                self._record(result)

                # Optional GUI update
                if (
                    self.tacto_sensor
                    and self.cfg.tacto_mujoco.get("visualize_gui", False)
                    and result["tacto_colors"] is not None
                ):
                    self.tacto_sensor.updateGUI(
                        result["tacto_colors"], result["tacto_depths"]
                    )

                # Rate limiting
                elapsed = time.time() - iter_start
                target_dt = 1.0 / self.cfg.pipeline.target_fps
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

                # Progress
                if self.current_frame_idx % 10 == 0:
                    fps = 1.0 / max(time.time() - iter_start, 1e-6)
                    total = time.time() - start_time
                    print(
                        f"Frame {self.current_frame_idx} | "
                        f"FPS: {fps:.1f} | "
                        f"Elapsed: {total:.1f}s | "
                        f"Success: {result['success']}"
                    )

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        finally:
            self.cleanup()

    # ------------------------------------------------------------------ #
    #                        RECORDING / CLEANUP                          #
    # ------------------------------------------------------------------ #

    def _record(self, result: Dict):
        self.trajectory_data["timestamps"].append(result["timestamp"])
        self.trajectory_data["object_poses"].append(result["object_pose"])
        self.trajectory_data["robot_joint_positions"].append(result["joint_positions"])
        self.trajectory_data["gripper_widths"].append(result["gripper_width"])
        self.trajectory_data["tacto_color_images"].append(result["tacto_colors"])
        self.trajectory_data["tacto_depth_images"].append(result["tacto_depths"])
        self.trajectory_data["force_outputs"].append(result["force_output"])
        self.trajectory_data["tracker_metrics"].append(result["tracker_metrics"])

    def get_object_trajectory(self) -> np.ndarray:
        """Return the full Nx4x4 object trajectory from the 3D tracker."""
        return self.pose_reconstructor.get_trajectory()

    def save_trajectory(self, output_path: Optional[str] = None):
        if output_path is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_dir = Path(self.cfg.output.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(out_dir / f"tacto_mujoco_trajectory_{ts}.npz")

        n = len(self.trajectory_data["timestamps"])
        print(f"\nSaving trajectory ({n} frames) to {output_path}...")

        np.savez_compressed(
            output_path,
            timestamps=np.array(self.trajectory_data["timestamps"]),
            object_poses=np.array(
                [p if p is not None else np.eye(4)
                 for p in self.trajectory_data["object_poses"]]
            ),
            robot_joint_positions=np.array(
                [j if j is not None else np.zeros(7)
                 for j in self.trajectory_data["robot_joint_positions"]]
            ),
            gripper_widths=np.array(
                [g if g is not None else 0.0
                 for g in self.trajectory_data["gripper_widths"]]
            ),
            object_trajectory=self.get_object_trajectory(),
        )
        print(f"  Saved: {output_path}")

    def cleanup(self):
        print("\n" + "=" * 80)
        print("CLEANING UP")
        print("=" * 80)

        self.save_trajectory()

        if self.orbbec_camera is not None:
            try:
                self.orbbec_camera.stop_stream()
            except Exception:
                pass

        if self.robot is not None:
            try:
                self.robot.call("set_guiding_mode", True)
            except Exception:
                pass

        cv2.destroyAllWindows()
        print("  Cleanup complete")


# ---------------------------------------------------------------------- #
#                              ENTRY POINT                                #
# ---------------------------------------------------------------------- #


def create_default_config(config_path: str):
    default_config = {
        "camera": {
            "width": 1920,
            "height": 1080,
            "intrinsics": {
                "fx": 1124.38,
                "fy": 1123.93,
                "cx": 951.31,
                "cy": 543.694,
            },
            "extrinsics_path": "",  # path/to/robotbase_camera_transform.npy
        },
        "robot": {"url": "http://ROBOT_IP:8080/RPC2"},
        "sam3": {"text_prompt": "strawberry"},
        "cad": {
            "model_path": "",  # path/to/object_mesh.obj
        },
        "tacto_mujoco": {
            "scene_xml": "",  # path/to/scene.xml
            "strawberry_body_name": "Strawberry",
            "touch_site_names": ["touch"],
            "digit_background": None,
            "tacto_width": 120,
            "tacto_height": 160,
            "visualize_gui": True,
            "show_depth": True,
            "zrange": 0.002,
            "timestep": 0.002,
            "sim_steps_per_frame": 10,
            "gripper_min_width_m": 0.0,
            "gripper_max_width_m": 0.13,
        },
        "force_control": {
            "sparsh_config_path": "",  # path/to/sparsh/cfg/force_estimation.yaml
            "controller_parameters": {
                "kp_slow": 0.0025,
                "kp_fast": 4.0,
                "kd": 0.001,
                "target_mean_normal": 0.064,
                "target_max_normal": 0.064,
                "target_mean_shear": 0.0342,
                "target_max_shear": 0.28,
                "delta_mean_shear_error_threshold": 0.005,
                "delta_max_shear_error_threshold": 0.03,
                "error_threshold": 0.003,
            },
        },
        "pipeline": {"target_fps": 10.0},
        "output": {
            "save_dir": "evaluation/static_grasping/results",
        },
    }

    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    OmegaConf.save(default_config, config_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Tacto-MuJoCo static grasping evaluation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="evaluation/static_grasping/cfg/tacto_mujoco_static_grasping.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds (default: run until Ctrl+C)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Config not found: {args.config}")
        print("Creating default config...")
        create_default_config(args.config)
        print(f"Default config created at {args.config}")
        print("Review and modify, then run again.")
        return

    cfg = OmegaConf.load(args.config)

    pipeline = TactoMujocoEvaluationPipeline(cfg)
    if not pipeline.initialize():
        print("Initialization failed")
        return

    pipeline.run(duration_sec=args.duration)


if __name__ == "__main__":
    main()
