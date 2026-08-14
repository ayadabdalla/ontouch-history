"""
Reusable DepthPatchRenderer class for rendering depth patches from MuJoCo simulations.

Usage:
    from touch.virtual.model_based.vision2touch.depth_patch import DepthPatchRenderer

    renderer = DepthPatchRenderer(
        scene_xml_path="path/to/model.xml",
        render_width=240,
        render_height=320
    )

    depth_patches = renderer.render_frame(
        object_pose=pose,
        robot_qpos=robot_state,
        gripper_width=gripper_width
    )
"""

import logging
import os
import tempfile
import numpy as np
import mujoco as mj
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import choose_arm_mapping
from touch.virtual.model_based.vision2touch.depth_patch.gripper_renderer_utils import (
    find_gripper_actuator,
    detect_ctrl_range,
    width_to_ctrl
)
from touch.virtual.model_based.vision2touch.depth_patch.object_renderer_utils import find_object_body, patch_object_mesh_in_xml


@dataclass
class RenderOutput:
    """Container for rendered depth patch outputs."""
    rgb: Dict[str, np.ndarray] = field(default_factory=dict)
    depth: Dict[str, np.ndarray] = field(default_factory=dict)
    depth_mm: Dict[str, np.ndarray] = field(default_factory=dict)


class DepthPatchRenderer:
    """
    Object-oriented renderer for generating depth patches from MuJoCo simulations.

    This class encapsulates the MuJoCo model, data, and renderer setup, providing
    a clean interface for rendering depth patches given robot state and object pose.

    Attributes:
        model: MuJoCo model instance
        data: MuJoCo data instance
        renderer: MuJoCo renderer instance
        cameras: List of camera names to render from
    """

    def __init__(
        self,
        scene_xml_path: str,
        render_width: int = 240,
        render_height: int = 320,
        cameras: Optional[List[str]] = None,
        gripper_min_width_m: float = 0.0,
        gripper_max_width_m: float = 0.08,
        gripper_default_cmd: float = 0.0,
        object_mesh_path: Optional[str] = None,
        object_scale_path: Optional[str] = None,
        object_body_name: str = "strawberry",
    ):
        """
        Initialize the DepthPatchRenderer.

        Args:
            scene_xml_path: Path to the MuJoCo scene XML file
            render_width: Width of rendered images
            render_height: Height of rendered images
            cameras: List of camera names to render from (default: ["cam_left_digit", "cam_right_digit"])
            gripper_min_width_m: Minimum gripper width in meters
            gripper_max_width_m: Maximum gripper width in meters
            gripper_default_cmd: Default gripper command when no width is provided
        """
        self.scene_xml_path = scene_xml_path
        self.render_width = render_width
        self.render_height = render_height
        self.gripper_min_width_m = gripper_min_width_m
        self.gripper_max_width_m = gripper_max_width_m
        self.gripper_default_cmd = gripper_default_cmd

        # Load MuJoCo model and data
        logging.info("Loading MuJoCo model: %s", scene_xml_path)
        if object_mesh_path is not None:
            scale = None
            if object_scale_path is not None:
                scale = np.load(object_scale_path)['scale']
                logging.info("Loaded object scale %s from: %s", scale, object_scale_path)
            logging.info("Replacing object mesh with: %s", object_mesh_path)
            patched_xml = patch_object_mesh_in_xml(scene_xml_path, object_mesh_path, scale=scale, object_body_name=object_body_name)
            xml_dir = os.path.dirname(os.path.abspath(scene_xml_path))
            tmp = tempfile.NamedTemporaryFile(mode='w', dir=xml_dir, suffix='.xml', delete=False)
            try:
                tmp.write(patched_xml)
                tmp.close()
                self.model = mj.MjModel.from_xml_path(tmp.name)
            finally:
                os.unlink(tmp.name)
        else:
            self.model = mj.MjModel.from_xml_path(scene_xml_path)
        self.data = mj.MjData(self.model)

        # Initialize renderer
        self.renderer = mj.Renderer(self.model, width=render_width, height=render_height)

        # Setup cameras
        default_cameras = ["cam_left_digit", "cam_right_digit"]
        self.cameras = cameras if cameras is not None else default_cameras
        self.cam_info = self._setup_cameras()

        # Setup arm mapping
        self.arm_idx, self.arm_names = choose_arm_mapping(self.model)
        logging.info("Arm mapping: %s", list(zip(range(7), self.arm_names, self.arm_idx)))

        # Actuator per arm joint. The arm actuators are position servos whose
        # ctrl defaults to zero, so anything that steps the model drives every
        # joint towards the zero configuration; set_robot_state holds them at the
        # commanded pose instead.
        self.arm_act_idx = self._map_arm_actuators()

        # Setup gripper actuator
        self.act_id = find_gripper_actuator(self.model)
        if self.act_id is not None:
            self.ctrl_lo, self.ctrl_hi = detect_ctrl_range(self.model, self.act_id)
            logging.info("Gripper actuator id=%d, ctrl range [%.1f, %.1f]",
                        self.act_id, self.ctrl_lo, self.ctrl_hi)
        else:
            self.ctrl_lo, self.ctrl_hi = 0.0, 255.0
            logging.warning("No gripper actuator found")

        self._warned_sim_steps = False

        # Find object body
        self.object_body = find_object_body(self.model, object_body_name)
        if self.object_body:
            mode, _, _, name = self.object_body
            logging.info("Found object body '%s' (mode=%s)", name, mode)
        else:
            logging.warning("No movable object body found in scene")

    def _setup_cameras(self) -> List[Tuple[int, str]]:
        """Setup and validate camera IDs."""
        cam_info = []
        for name in self.cameras:
            cid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, name)
            if cid >= 0:
                cam_info.append((cid, name))
            else:
                logging.warning("Camera '%s' not found in model", name)

        if not cam_info:
            logging.warning("No named digit cameras found")
        else:
            logging.info("Using cameras: %s", [n for _, n in cam_info])

        return cam_info

    def _map_arm_actuators(self) -> List[Optional[int]]:
        """Actuator id driving each arm joint, or None where there is none."""
        qpos_to_act: Dict[int, int] = {}
        for a in range(self.model.nu):
            if self.model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT:
                continue
            jid = int(self.model.actuator_trnid[a, 0])
            qpos_to_act[int(self.model.jnt_qposadr[jid])] = a
        return [qpos_to_act.get(int(adr)) for adr in self.arm_idx]

    def set_robot_state(self, robot_qpos: np.ndarray) -> None:
        """
        Set the robot arm joint positions.

        Also parks each arm actuator's setpoint on the commanded angle. The
        rendering path is kinematic and never integrates, but ``step_simulation``
        is public: without this, stepping would drive the arm towards ctrl=0 and
        walk the DIGIT cameras several millimetres off the requested pose.

        Args:
            robot_qpos: Array of 7 joint positions for the robot arm
        """
        qpos = np.asarray(robot_qpos).flatten()
        if len(qpos) < 7:
            raise ValueError(f"Expected 7 joint positions, got {len(qpos)}")
        self.data.qpos[self.arm_idx] = qpos[:7]
        for value, act in zip(qpos[:7], self.arm_act_idx):
            if act is not None:
                self.data.ctrl[act] = float(value)
        self.data.qvel[:] = 0.0

    def set_gripper_width(self, gripper_width: Optional[float] = None) -> None:
        """
        Place the fingers for a reported gripper width.

        The width is normalised through ``[gripper_min_width_m,
        gripper_max_width_m] -> [ctrl_lo, ctrl_hi]`` exactly as before, but the
        resulting servo setpoint is written straight into the finger joints
        rather than integrated towards. ``render_frame`` never steps, so a bare
        ``data.ctrl`` write would leave the fingers at their rest position.

        Args:
            gripper_width: Gripper width in meters, normalized [0,1], or raw command.
                          If None, uses default command.
        """
        travel = self._resolve_finger_travel(gripper_width)
        if travel is None:
            return
        for adr in self._finger_qpos_adr():
            self.data.qpos[adr] = travel
        if self.act_id is not None:
            # Keep the actuator setpoint consistent with the placement, so a
            # caller that does step the model holds the fingers where they are.
            self.data.ctrl[self.act_id] = self._travel_to_ctrl(travel)

    def _finger_qpos_adr(self) -> List[int]:
        """qpos addresses of the slide joints on the bodies carrying the DIGIT
        cameras. Located by structure rather than by name so the renderer keeps
        working on a scene whose joints are not called ``finger_joint*_0``."""
        adrs: List[int] = []
        for cam_id, _ in self.cam_info:
            body_id = int(self.model.cam_bodyid[cam_id])
            adr = int(self.model.body_jntadr[body_id])
            for k in range(int(self.model.body_jntnum[body_id])):
                j = adr + k
                if self.model.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE:
                    continue
                qadr = int(self.model.jnt_qposadr[j])
                if qadr not in adrs:
                    adrs.append(qadr)
        return adrs

    def _ctrl_to_travel(self, ctrl: float) -> float:
        """Position-servo setpoint implied by a raw actuator command."""
        gain = float(self.model.actuator_gainprm[self.act_id][0])
        bias = float(self.model.actuator_biasprm[self.act_id][1])
        if abs(bias) < 1e-12:
            return 0.0
        return ctrl * gain / -bias

    def _travel_to_ctrl(self, travel: float) -> float:
        gain = float(self.model.actuator_gainprm[self.act_id][0])
        bias = float(self.model.actuator_biasprm[self.act_id][1])
        if abs(gain) < 1e-12:
            return self.gripper_default_cmd
        return float(np.clip(travel * -bias / gain, self.ctrl_lo, self.ctrl_hi))

    def _resolve_finger_travel(self, gripper_width: Optional[float]) -> Optional[float]:
        """Finger travel in metres for a requested width, or None to leave as is."""
        if self.act_id is None:
            return None
        if gripper_width is None:
            ctrl = self.gripper_default_cmd
        else:
            converted = width_to_ctrl(
                [gripper_width], self.ctrl_lo, self.ctrl_hi,
                self.gripper_min_width_m, self.gripper_max_width_m,
            )
            ctrl = float(converted[0]) if converted is not None and len(converted) else self.gripper_default_cmd
        return self._ctrl_to_travel(float(ctrl))

    def set_object_pose(
        self,
        position: Optional[np.ndarray] = None,
        quaternion: Optional[np.ndarray] = None
    ) -> bool:
        """
        Set the object (e.g., strawberry) pose in the scene.

        Args:
            position: 3D position [x, y, z]
            quaternion: Quaternion [w, x, y, z] (MuJoCo convention)

        Returns:
            True if pose was set successfully, False otherwise
        """
        if self.object_body is None:
            return False

        if position is None or quaternion is None:
            return False

        mode, _, handle, _ = self.object_body

        if mode == "mocap":
            self.data.mocap_pos[handle] = position
            self.data.mocap_quat[handle] = quaternion
        elif mode == "free":
            qadr = handle
            self.data.qpos[qadr:qadr+7] = np.array([
                position[0], position[1], position[2],
                quaternion[0], quaternion[1], quaternion[2], quaternion[3]
            ])
        else:
            return False

        return True

    def step_simulation(self, n_steps: int = 10) -> None:
        """
        Step the simulation forward.

        Not used by :meth:`render_frame`, which places the scene kinematically.
        Retained for callers that genuinely want dynamics; note that stepping
        integrates the object's free joint, so any pose set beforehand will drift
        (roughly 2 mm of free fall over 10 steps at the default timestep).

        Args:
            n_steps: Number of simulation steps to perform
        """
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)
        for _ in range(n_steps):
            mj.mj_step(self.model, self.data)

    def forward(self) -> None:
        """Recompute kinematics for the current qpos without integrating."""
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)

    def render_cameras(self) -> RenderOutput:
        """
        Render RGB and depth images from all configured cameras.

        Returns:
            RenderOutput containing rgb, depth (meters), and depth_mm dictionaries
        """
        output = RenderOutput()

        for _, cam_name in self.cam_info:
            # RGB rendering
            self.renderer.update_scene(self.data, camera=cam_name)
            rgb = self.renderer.render()  # HxWx3 uint8

            # Depth rendering (meters)
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera=cam_name)
            depth_m = self.renderer.render()  # HxW float32
            self.renderer.disable_depth_rendering()

            # Store outputs
            output.rgb[cam_name] = rgb
            output.depth[cam_name] = depth_m
            output.depth_mm[cam_name] = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)

        return output

    def render_frame(
        self,
        object_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        robot_qpos: Optional[np.ndarray] = None,
        gripper_width: Optional[float] = None,
        n_sim_steps: int = 10
    ) -> RenderOutput:
        """
        Render a single frame with the given robot and object state.

        This is the main entry point for rendering depth patches. It sets up
        the scene state and renders from all configured cameras.

        Args:
            object_pose: Tuple of (position, quaternion) for the object, or None
            robot_qpos: Array of 7 joint positions for the robot arm
            gripper_width: Gripper width (meters, normalized, or raw command)
            n_sim_steps: Deprecated and ignored. The scene is placed
                kinematically: every element of it — arm joints, finger travel,
                object pose — is known exactly, so integrating towards it could
                only move things away from what was asked for. It did: stepping
                10 times dropped the object 2.2 mm under gravity and slid the
                DIGIT cameras 3.7 mm as the unset arm actuators pulled towards
                the zero configuration.

        Returns:
            RenderOutput containing rgb, depth, and depth_mm dictionaries
            keyed by camera name

        Example:
            >>> renderer = DepthPatchRenderer(scene_xml_path="model.xml")
            >>> output = renderer.render_frame(
            ...     object_pose=(position, quaternion),
            ...     robot_qpos=joint_positions,
            ...     gripper_width=0.05
            ... )
            >>> left_depth = output.depth["cam_left_digit"]
            >>> right_depth = output.depth["cam_right_digit"]
        """
        # Set robot state
        if robot_qpos is not None:
            self.set_robot_state(robot_qpos)

        # Set gripper
        self.set_gripper_width(gripper_width)

        # Set object pose
        if object_pose is not None:
            if isinstance(object_pose, tuple) and len(object_pose) == 2:
                position, quaternion = object_pose
            else:
                pose_matrix = object_pose
                position = pose_matrix[:3, 3]
                # Convert rotation matrix to quaternion (w, x, y, z)
                rot_matrix = pose_matrix[:3, :3]
                rot_matrix_flat = np.asarray(rot_matrix, dtype=np.float64).reshape(9)
                quaternion = np.zeros(4, dtype=np.float64)
                mj.mju_mat2Quat(quaternion, rot_matrix_flat)
            if not self.set_object_pose(position, quaternion):
                logging.warning("render_frame: failed to set object pose")

        if n_sim_steps and not self._warned_sim_steps:
            self._warned_sim_steps = True
            logging.info("render_frame: n_sim_steps=%d ignored — the scene is "
                         "placed kinematically.", n_sim_steps)

        # Kinematics only: no integration, so nothing drifts off the requested pose.
        self.forward()

        # Render and return
        return self.render_cameras()

    def get_camera_names(self) -> List[str]:
        """Return list of active camera names."""
        return [name for _, name in self.cam_info]

    def close(self) -> None:
        """Clean up renderer resources."""
        if hasattr(self, 'renderer') and self.renderer is not None:
            del self.renderer
            self.renderer = None

    def __del__(self):
        """Destructor to ensure cleanup."""
        self.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, *_):
        """Context manager exit."""
        self.close()
        return False
