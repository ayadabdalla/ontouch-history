"""Fine-tune the camera→robot extrinsics against the first-contact grasp geometry.

Premise
-------
When the DIGIT gels first report contact, the object is between the two fingers
and — for a deliberate, centred grasp — its centre coincides with the centre of
the gripper. That gives one 3-D equation per recording that the *vision* pipeline
must satisfy, with no fiducial and no extra data collection:

    T_robot_from_cam · p_object(cam)  ==  gripper_centre(robot)   at t = first contact

``T_robot_from_cad`` (object centre in robot frame) is written by the offline
tracker as ``E · T_cam_from_cad`` with ``E`` the recorded camera extrinsics, so a
left-multiplied correction on the object position is exactly a correction of the
extrinsics:

    E' = ΔT · E        p'(robot) = ΔT · p(robot)

The object centre is the pose translation: both trackers register a mesh whose
origin sits at its own centroid (``threed_icp_track_object_offline.load_mesh_as_pcd``
centres the sampled cloud and adds the observation centroid back), and the
renderer re-centres the same mesh on its vertex mean — the two differ by well
under a millimetre on these meshes.

The gripper centre is the midpoint of the two DIGIT cameras under MuJoCo forward
kinematics of the recorded joint angles — the very frames the depth patches are
rendered from, so minimising this residual is minimising the patch misalignment
the D2T model is trained on. It is independent of gripper width: the fingers
travel symmetrically, so the midpoint does not move as they close.

Two correction models are fitted:

* ``translation`` — Δt = weighted mean of (c - p), 3 DoF. Always well posed.
* ``rigid`` — Kabsch/Umeyama alignment of the object centres onto the gripper
  centres, 6 DoF. Only identifiable if the first-contact points span a volume;
  the report prints the spread (principal extents) so a degenerate fit is
  visible rather than silent.

Both are reported with leave-one-*instance*-out cross-validation, which is the
number that matters: with a handful of recordings a 6-DoF fit can drive the
in-sample residual to zero while making a held-out recording worse.

What the residual is *not*
--------------------------
It is not pure extrinsics error. It also carries the grasp itself being
off-centre, the tracker's own pose error at that frame, and the mesh centroid
differing from the true object centre. Those are zero-mean across instances at
best; the fit absorbs whatever is common to all of them, which is the extrinsics
bias we are after, and the per-instance residual spread printed in the report is
the floor below which the correction means nothing.

Usage
-----
    python -m touch.dataset.scripts.calibrate_extrinsics_from_first_contact
    CALIB_FIRST_CONTACT_CFG=/path/to/cfg.yaml python -m touch.dataset.scripts...

Config: ../cfg/calibrate_extrinsics_from_first_contact.yaml
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mujoco as mj
import numpy as np
from omegaconf import OmegaConf

from touch.dataset.d2t_dataset import digit_contact_scores
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import (
    DEFAULT_DEPTH_INLIER_THRESH_M,
    DEFAULT_MIN_MASK_IOU,
    SCORE_TRUNCATED,
    best_pose_by_rmse,
    load_threed_object_poses,
    reject_high_rmse_poses,
)
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import (
    load_depth_inlier_thresh,
    load_extrinsics_override,
)
from touch.virtual.model_based.vision2touch.depth_patch.math_renderer_utils import maybe_deg2rad
from touch.virtual.model_based.vision2touch.depth_patch.robot_renderer_utils import choose_arm_mapping, ensure_Tx7

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

cfg_dir = os.path.dirname(os.path.abspath(__file__))
cfg_path = os.environ.get(
    "CALIB_FIRST_CONTACT_CFG",
    os.path.join(cfg_dir, "../cfg/calibrate_extrinsics_from_first_contact.yaml"),
)

AXES = ("closing", "approach", "third")


# --------------------------------------------------------------------------- #
# recordings
# --------------------------------------------------------------------------- #
def find_recordings(cfg) -> List[Tuple[str, str, str]]:
    """(instance_name, object_type, extracted_recording_dir), instance-sorted.

    Instance names are sorted numerically on their trailing index so that
    ``max_instances: 13`` means strawberry_0..12, not the lexicographic first 13.
    """
    root = cfg.data.root
    wanted = OmegaConf.to_container(cfg.data.objects, resolve=True)
    max_instances = cfg.data.get("max_instances", None)
    found: List[Tuple[str, str, str]] = []
    for obj_type, instances_filter in sorted(wanted.items()):
        type_dir = os.path.join(root, obj_type)
        if not os.path.isdir(type_dir):
            logging.warning("Object type dir not found: %s; skipping.", type_dir)
            continue
        for instance in sorted(os.listdir(type_dir), key=_instance_sort_key):
            if instances_filter is not None and instance not in instances_filter:
                continue
            index = _instance_index(instance)
            if max_instances is not None and index is not None and index >= int(max_instances):
                continue
            instance_dir = os.path.join(type_dir, instance)
            if not os.path.isdir(instance_dir):
                continue
            for recording in sorted(os.listdir(instance_dir)):
                if not recording.startswith(cfg.data.extracted_prefix):
                    continue
                recording_dir = os.path.join(instance_dir, recording)
                if os.path.isdir(recording_dir):
                    found.append((instance, obj_type, recording_dir))
    return found


def _instance_index(name: str) -> Optional[int]:
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def _instance_sort_key(name: str) -> Tuple[int, object]:
    index = _instance_index(name)
    return (0, index) if index is not None else (1, name)


# --------------------------------------------------------------------------- #
# contact
# --------------------------------------------------------------------------- #
def contact_scores(recording_dir: str, side: str, cfg) -> np.ndarray:
    """``digit_contact_scores`` for one side, memoised on disk.

    Decoding and background-subtracting a ~700-frame DIGIT stream costs tens of
    seconds, and the point of this script is to re-run it while sweeping the
    threshold. The score is threshold-free, so the cache is too and a whole sweep
    costs one pass over the frames. The key covers every parameter that does change
    the answer plus the frame count, so a re-extracted recording invalidates itself.
    """
    paths = sorted(glob.glob(os.path.join(recording_dir, f"digit_{side}_frames", "*")))
    if not paths:
        return np.zeros(0, dtype=np.float32)

    cache_dir = cfg.contact.get("cache_dir", None)
    cache_file = None
    if cache_dir:
        key = json.dumps(
            {
                "dir": os.path.abspath(recording_dir),
                "side": side,
                "n": len(paths),
                "window": int(cfg.contact.window),
                "bg_frame": int(cfg.contact.bg_frame),
            },
            sort_keys=True,
        )
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest() + ".npy")
        if os.path.isfile(cache_file):
            return np.load(cache_file)

    scores = digit_contact_scores(
        paths,
        bg_frame=int(cfg.contact.bg_frame),
        window=int(cfg.contact.window),
    )
    if cache_file:
        np.save(cache_file, scores)
    return scores


def combine_sides(left: np.ndarray, right: np.ndarray, require: str) -> np.ndarray:
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    if require == "both":
        return left & right
    if require == "either":
        return left | right
    if require == "left":
        return left
    if require == "right":
        return right
    raise ValueError(f"contact.require must be both|either|left|right, got {require!r}")


def first_contact_index(flags: np.ndarray, min_run: int) -> Optional[int]:
    """First frame that begins ``min_run`` sustained contact frames.

    ``min_run`` rejects a single-frame blip — the detector is a std-dev over a
    rolling window and one bumped cable spikes it. A real grasp holds.
    """
    run = max(int(min_run), 1)
    for i in range(len(flags) - run + 1):
        if flags[i : i + run].all():
            return i
    return None


# --------------------------------------------------------------------------- #
# gripper kinematics
# --------------------------------------------------------------------------- #
class GripperKinematics:
    """Forward kinematics of the DIGIT pair, straight off the render scene.

    Uses the same XML and the same joint mapping as ``DepthPatchRenderer`` but
    never builds a GL renderer — this runs headless on a machine with no EGL.
    """

    def __init__(self, xml_path: str, cameras: Tuple[str, str] = ("cam_left_digit", "cam_right_digit")):
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)
        self.arm_idx, self.arm_names = choose_arm_mapping(self.model)
        self.cam_ids = []
        for name in cameras:
            cid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise KeyError(f"Camera '{name}' not in {xml_path}")
            self.cam_ids.append(cid)

    def centre(self, qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(centre, frame) of the gripper in robot base frame.

        ``frame`` has the gripper axes as columns: closing (left→right), approach
        (the gels' viewing direction, averaged over both cameras and made
        perpendicular to closing), and their cross product. Residuals resolved in
        it separate "not centred between the gels" from "too deep / too shallow",
        which the robot-frame axes mix together.
        """
        self.data.qpos[self.arm_idx] = np.asarray(qpos, dtype=float).ravel()[:7]
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)

        left_pos = np.array(self.data.cam_xpos[self.cam_ids[0]], dtype=float)
        right_pos = np.array(self.data.cam_xpos[self.cam_ids[1]], dtype=float)
        centre = 0.5 * (left_pos + right_pos)

        closing = right_pos - left_pos
        closing /= np.linalg.norm(closing) + 1e-12
        # MuJoCo cameras look down -z of their own frame.
        look = -0.5 * (
            self.data.cam_xmat[self.cam_ids[0]].reshape(3, 3)[:, 2]
            + self.data.cam_xmat[self.cam_ids[1]].reshape(3, 3)[:, 2]
        )
        approach = look - closing * float(look @ closing)
        norm = np.linalg.norm(approach)
        approach = approach / norm if norm > 1e-9 else np.cross(closing, [0.0, 0.0, 1.0])
        third = np.cross(closing, approach)
        return centre, np.column_stack([closing, approach, third])


# --------------------------------------------------------------------------- #
# samples
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """One frame contributing to the fit."""
    instance: str
    frame: int
    contact_frame: int
    pose_key: str
    p_object: np.ndarray          # object centre, robot frame [3]
    c_gripper: np.ndarray         # gripper centre, robot frame [3]
    gripper_frame: np.ndarray     # [3,3], axes as columns
    camera_origin: np.ndarray     # camera centre, robot frame [3] — defines the viewing ray
    gripper_width_m: float
    fitness: float
    rmse: float
    weight: float = 1.0           # set so each instance carries the same total weight

    @property
    def ray(self) -> np.ndarray:
        """Unit vector from the camera to the object, in robot frame.

        The direction the depth measurement is *along*, and so the direction the
        residual is least trustworthy in.
        """
        v = self.p_object - self.camera_origin
        return v / (np.linalg.norm(v) + 1e-12)


@dataclass
class InstanceRecord:
    """Everything about one recording, for the report."""
    instance: str
    recording_dir: str
    contact_frame: int
    left_contact_frame: Optional[int]
    right_contact_frame: Optional[int]
    observations: List[Observation] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    kinematics_check: Optional[Dict[str, object]] = None


def _first_true(flags: np.ndarray) -> Optional[int]:
    idx = np.flatnonzero(flags)
    return int(idx[0]) if len(idx) else None


def collect(cfg) -> List[InstanceRecord]:
    kinematics = GripperKinematics(cfg.simulation.xml)
    pose_keys = list(cfg.pose["keys"])
    score_mode = str(cfg.pose.get("score", SCORE_TRUNCATED))
    aggregate = str(cfg.pose.get("aggregate", "first"))
    # Feeding this script its own output re-measures the residual under the
    # corrected calibration: the closed loop that says whether the correction
    # actually landed, rather than whether it fitted.
    extrinsics_override = load_extrinsics_override(cfg.pose.get("extrinsics_override", None))
    if aggregate not in ("first", "contact_window"):
        raise ValueError(f"pose.aggregate must be first|contact_window, got {aggregate!r}")

    records: List[InstanceRecord] = []
    for instance, _obj_type, recording_dir in find_recordings(cfg):
        threed_object_dir = os.path.join(recording_dir, cfg.data_layout.threed_object_dir)
        npy_path = os.path.join(threed_object_dir, "threed_object.npy")
        if not os.path.isfile(npy_path):
            logging.warning("%s: no threed_object.npy; skipping.", instance)
            continue

        # camera_to_world=None: every pose carries T_robot_from_cad, which is what
        # load_threed_object_poses prefers. A recording without it would land in
        # camera frame and is rejected below rather than silently mis-fitted.
        poses_by_key, n_pose_frames = load_threed_object_poses(
            npy_path, pose_keys, camera_to_world=None,
            extrinsics_override=extrinsics_override,
        )
        if n_pose_frames == 0:
            logging.warning("%s: threed_object.npy holds no poses; skipping.", instance)
            continue
        if not extrinsics_override and not _poses_are_robot_frame(npy_path, pose_keys):
            logging.warning("%s: poses carry no T_robot_from_cad (camera frame); skipping.", instance)
            continue

        depth_inlier_thresh_m = (
            load_depth_inlier_thresh(
                threed_object_dir,
                default=float(cfg.pose.get("depth_inlier_thresh_m", DEFAULT_DEPTH_INLIER_THRESH_M)),
            )
            if score_mode == SCORE_TRUNCATED
            else DEFAULT_DEPTH_INLIER_THRESH_M
        )
        reject_high_rmse_poses(
            poses_by_key,
            cfg.pose.get("rmse_reject_percentile", None),
            depth_inlier_thresh_m,
            max_pose_score_m=cfg.pose.get("max_pose_score_m", None),
            score=score_mode,
        )

        camera_origins = _camera_origins(recording_dir, cfg, extrinsics_override)

        threshold = float(cfg.contact.threshold)
        left = contact_scores(recording_dir, "left", cfg) > threshold
        right = contact_scores(recording_dir, "right", cfg) > threshold
        contact = combine_sides(left, right, str(cfg.contact.require))
        t_contact = first_contact_index(contact, int(cfg.contact.min_run))
        if t_contact is None:
            logging.warning("%s: no contact at threshold %.4g; skipping.",
                            instance, float(cfg.contact.threshold))
            continue

        joints = maybe_deg2rad(ensure_Tx7(np.load(os.path.join(recording_dir, cfg.data_layout.traj))))
        widths = np.load(
            os.path.join(recording_dir, cfg.data_layout.gripper_widths, "gripper_widths.npy"),
            allow_pickle=True,
        ).reshape(-1)

        record = InstanceRecord(
            instance=instance,
            recording_dir=recording_dir,
            contact_frame=int(t_contact),
            left_contact_frame=_first_true(left),
            right_contact_frame=_first_true(right),
            kinematics_check=kinematics_check(kinematics, recording_dir, cfg),
        )

        def observe(frame: int) -> Optional[Observation]:
            key, p, _q, fitness, meta = best_pose_by_rmse(
                poses_by_key, pose_keys, frame,
                min_fitness=float(cfg.pose.min_fitness),
                min_mask_iou=float(cfg.pose.get("min_mask_iou", DEFAULT_MIN_MASK_IOU)),
                depth_inlier_thresh_m=depth_inlier_thresh_m,
                score=score_mode,
            )
            if p is None or frame >= len(joints):
                return None
            centre, axes = kinematics.centre(joints[frame])
            origin = camera_origins.get(str(key))
            if origin is None:
                # No recorded extrinsics for the camera that produced this pose:
                # fall back to the object itself, which makes the ray undefined but
                # leaves the plain translation and rigid fits unaffected.
                origin = np.asarray(p, dtype=float) - np.array([0.0, 0.0, 1.0])
            return Observation(
                instance=instance,
                frame=int(frame),
                contact_frame=int(t_contact),
                pose_key=str(key),
                p_object=np.asarray(p, dtype=float),
                c_gripper=centre,
                gripper_frame=axes,
                camera_origin=origin,
                gripper_width_m=float(widths[frame]) if frame < len(widths) else float("nan"),
                fitness=float(fitness) if np.isfinite(fitness) else float("nan"),
                rmse=float(meta.get("rmse", float("nan"))),
            )

        if aggregate == "first":
            # Earliest frame at or after first contact that is still in contact and
            # has a pose passing the gates. The tracker drops frames it cannot
            # explain, and first contact is exactly when the fingers begin to
            # occlude the object, so an exact hit is not guaranteed.
            #
            # The search runs forward only, and re-checks the contact flag. Walking
            # backwards would buy a pose at the price of the premise: every frame
            # before ``t_contact`` is one where the two gels are *not* both touching,
            # so the object is not yet held between them and there is no reason for
            # its centre to be at the gripper centre. The right gel here reads
            # contact 60-364 frames early, so those frames are not merely
            # uninformative — they are the ones the both-sensor rule exists to
            # exclude. The offset that was accepted is reported either way.
            for offset in range(int(cfg.pose.search_window) + 1):
                frame = t_contact + offset
                if not (frame < len(contact) and contact[frame]):
                    continue
                obs = observe(frame)
                if obs is not None:
                    if offset:
                        record.notes.append(f"pose taken {offset:+d} frames after contact")
                    record.observations.append(obs)
                    break
        else:
            # Every gated frame in the grasp window starting at first contact. The
            # object stays held between the gels for its whole duration, so each
            # frame is another draw on the same geometric constraint, with the
            # tracker's per-frame noise averaged down.
            span = int(cfg.pose.contact_window_frames)
            for frame in range(t_contact, min(t_contact + span, n_pose_frames)):
                if not (frame < len(contact) and contact[frame]):
                    continue
                obs = observe(frame)
                if obs is not None:
                    record.observations.append(obs)

        if not record.observations:
            logging.warning(
                "%s: no pose passing the gates in the contact window from frame %d; skipping.",
                instance, t_contact,
            )
            continue

        # One instance, one vote: a recording the tracker happened to follow for
        # 200 frames must not outweigh eight recordings contributing one frame each.
        for obs in record.observations:
            obs.weight = 1.0 / len(record.observations)

        offsets = np.array([o.c_gripper - o.p_object for o in record.observations])
        logging.info(
            "%s: contact@%d, %d observation(s), |c-p| median %.1f mm",
            instance, t_contact, len(record.observations),
            1e3 * float(np.median(np.linalg.norm(offsets, axis=1))),
        )
        records.append(record)

    return records


def _camera_origins(recording_dir: str, cfg, extrinsics_override=None) -> Dict[str, np.ndarray]:
    """Camera centre in robot frame per camera.

    Must come from the *same* extrinsics that put the poses in the robot frame:
    the ray is ``unit(p_robot - E[:3, 3])``, which equals the camera-frame viewing
    direction rotated into the robot frame only when ``p_robot = E @ p_cam`` for
    that same ``E``. Reading the origin from metadata while the poses were rebuilt
    with an override silently tilts the ray — a 42 mm correction at 120 mm range
    swings it by ~20°, which is enough to reshuffle what counts as lateral versus
    axial and make a before/after comparison meaningless.
    """
    meta_path = os.path.join(recording_dir, cfg.data_layout.metadata)
    origins = {}
    if os.path.isfile(meta_path):
        meta = np.load(meta_path, allow_pickle=True).item()
        origins = {
            key: np.asarray(matrix, dtype=float)[:3, 3]
            for key, matrix in (meta.get("camera_extrinsics", {}) or {}).items()
        }
    for key, matrix in (extrinsics_override or {}).items():
        origins[key] = np.asarray(matrix, dtype=float)[:3, 3]
    return origins


def kinematics_check(kinematics: GripperKinematics, recording_dir: str, cfg, stride: int = 25):
    """How far the simulated gripper centre sits from the robot's own reported TCP.

    The arm's link lengths, the finger offsets and the DIGIT mounting distance all
    live in the MuJoCo XML, and none of them were measured against this robot. The
    controller reports ``O_T_EE`` per frame, and on this setup the flange-to-EE
    transform was configured to land on the gel centre — the same point the
    midpoint of the two DIGIT cameras defines. Their disagreement is therefore a
    direct read of the model error, and it is a floor on this whole calibration:
    no extrinsics correction can do better than the kinematics it is measured
    against. Returns None when the recording has no ``robot_poses``.
    """
    poses_rel = cfg.data_layout.get("robot_poses", None)
    if not poses_rel:
        return None
    path = os.path.join(recording_dir, poses_rel)
    if not os.path.isfile(path):
        return None
    poses = np.load(path, allow_pickle=True)
    joints = maybe_deg2rad(ensure_Tx7(np.load(os.path.join(recording_dir, cfg.data_layout.traj))))
    n = min(len(poses), len(joints))
    deltas = []
    for t in range(0, n, max(int(stride), 1)):
        pose = np.asarray(poses[t], dtype=float)
        if pose.shape != (4, 4):
            return None
        centre, _axes = kinematics.centre(joints[t])
        deltas.append(centre - pose[:3, 3])
    if not deltas:
        return None
    deltas = np.array(deltas)
    norms = np.linalg.norm(deltas, axis=1)
    return {
        "n_frames": int(len(deltas)),
        "mean_offset_mm": [float(1e3 * v) for v in deltas.mean(axis=0)],
        "std_offset_mm": [float(1e3 * v) for v in deltas.std(axis=0)],
        "mean_distance_mm": float(1e3 * norms.mean()),
        "max_distance_mm": float(1e3 * norms.max()),
    }


def _poses_are_robot_frame(npy_path: str, pose_keys) -> bool:
    """Whether the stored poses carry ``T_robot_from_cad``.

    ``load_threed_object_poses`` falls back to the raw camera-frame pose when the
    extras lack it and ``camera_to_world`` is None, with nothing in the return
    value to distinguish the two. Fitting a base-frame correction to camera-frame
    points would produce a confident, meaningless matrix, so check the source.
    """
    try:
        recon = np.load(npy_path, allow_pickle=True)
    except Exception:
        return False
    for entry in recon:
        if not isinstance(entry, dict):
            continue
        for key in pose_keys:
            payload = entry.get(key)
            extras = getattr(payload, "extras", None)
            if extras is not None:
                return "T_robot_from_cad" in extras
    return False


def stack(records: List[InstanceRecord]):
    obs = [o for r in records for o in r.observations]
    P = np.array([o.p_object for o in obs])
    C = np.array([o.c_gripper for o in obs])
    W = np.array([o.weight for o in obs])
    R = np.array([o.ray for o in obs])
    frames = [o.gripper_frame for o in obs]
    instances = [o.instance for o in obs]
    return P, C, W, R, frames, instances


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
def fit_translation(P: np.ndarray, C: np.ndarray, W: np.ndarray, R: np.ndarray) -> np.ndarray:
    """4×4 correction with ΔR = I; the weighted least-squares Δt is the weighted
    mean residual. ``R`` (viewing rays) is unused — every axis is trusted equally."""
    T = np.eye(4)
    T[:3, 3] = np.average(C - P, axis=0, weights=W)
    return T


LATERAL_RCOND = 0.15


def fit_translation_lateral(P: np.ndarray, C: np.ndarray, W: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Translation fitted to the residual *across* the camera's viewing rays only.

    The two error sources in ``c - p`` are not comparable. Sideways, the tracker
    is pinned by the segmentation mask — reprojecting the pose lands within a few
    pixels of the mask centroid — so a lateral offset that repeats across
    recordings is extrinsics. Along the ray it is pinned only by depth against a
    mesh whose scale is itself estimated from that depth, on a view the fingers
    are busy occluding; that component scatters by tens of millimetres with no
    consistent sign and is not extrinsics error at all. Averaging the two together
    lets depth noise drag the correction off the offset that is actually there.

    Minimises Σ w ‖Π_i (c_i - p_i - Δt)‖² with Π_i = I - r_i r_iᵀ. Solved through
    a pseudo-inverse with a relative eigenvalue cutoff: the rays span a narrow
    cone, so Σ w Π is near-singular along the mean viewing direction — exactly the
    direction being deliberately ignored — and a plain inverse would amplify it.
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, c, w, r in zip(P, C, W, R):
        projector = np.eye(3) - np.outer(r, r)
        A += w * projector
        b += w * projector @ (c - p)
    T = np.eye(4)
    T[:3, 3] = np.linalg.pinv(A, rcond=LATERAL_RCOND) @ b
    return T


def fit_rigid(P: np.ndarray, C: np.ndarray, W: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Weighted Kabsch: the rotation+translation taking object centres onto
    gripper centres."""
    p_mean = np.average(P, axis=0, weights=W)
    c_mean = np.average(C, axis=0, weights=W)
    H = ((P - p_mean) * W[:, None]).T @ (C - c_mean)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c_mean - R @ p_mean
    return T


def apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


# Insertion-ordered: the summary prints them in this order.
FITTERS = {
    "translation": fit_translation,
    "translation_lateral": fit_translation_lateral,
    "rigid": fit_rigid,
}


def _weighted_rms(values: np.ndarray, W: np.ndarray) -> float:
    return float(np.sqrt(np.average(np.square(values), weights=W)))


def residual_stats(P, C, W, R, frames, instances) -> Dict[str, object]:
    """Residual norms, decomposed in the gripper frame and along the viewing ray.

    ``camera_axial`` is the component along the camera→object ray (depth, the
    untrustworthy direction) and ``camera_lateral`` the magnitude across it. Their
    ratio is the diagnostic: a lateral offset with a consistent sign is extrinsics,
    an axial one that averages to nothing is tracker depth noise.
    """
    delta = C - P
    norms = np.linalg.norm(delta, axis=1)
    local = np.array([f.T @ d for f, d in zip(frames, delta)])  # [N,3] closing/approach/third
    axial = np.einsum("ij,ij->i", delta, R)
    lateral = np.linalg.norm(delta - axial[:, None] * R, axis=1)
    per_instance = {}
    for name in sorted(set(instances), key=_instance_sort_key):
        mask = np.array([i == name for i in instances])
        per_instance[name] = float(1e3 * np.median(norms[mask]))
    return {
        "rms_mm": float(1e3 * _weighted_rms(norms, W)),
        "median_mm": float(1e3 * np.median(norms)),
        "max_mm": float(1e3 * norms.max()),
        "per_instance_median_mm": per_instance,
        "robot_frame_mean_mm": [float(1e3 * v) for v in np.average(delta, axis=0, weights=W)],
        "gripper_frame_mean_mm": {
            axis: float(1e3 * np.average(local[:, i], weights=W)) for i, axis in enumerate(AXES)
        },
        "gripper_frame_rms_mm": {
            axis: float(1e3 * _weighted_rms(local[:, i], W)) for i, axis in enumerate(AXES)
        },
        "camera_axial_mean_mm": float(1e3 * np.average(axial, weights=W)),
        "camera_axial_rms_mm": float(1e3 * _weighted_rms(axial, W)),
        "camera_lateral_mean_mm": float(1e3 * np.average(lateral, weights=W)),
        "camera_lateral_rms_mm": float(1e3 * _weighted_rms(lateral, W)),
    }


def leave_one_instance_out(P, C, W, R, frames, instances, model: str) -> Dict[str, object]:
    """Held-out residual per instance: fit on the others, measure on this one.

    In-sample residual always falls when the model gains parameters; this is the
    only figure that says whether the extra parameters describe the setup or the
    sample. Held out by *instance*, since frames within one recording are not
    independent draws.
    """
    names = sorted(set(instances), key=_instance_sort_key)
    if len(names) < 3:
        return {"note": f"need >=3 instances for leave-one-out, have {len(names)}"}
    fitter = FITTERS[model]
    per_instance, held_norms, held_local, held_weights, held_lateral = {}, [], [], [], []
    for name in names:
        mask = np.array([i == name for i in instances])
        T = fitter(P[~mask], C[~mask], W[~mask], R[~mask])
        delta = C[mask] - apply(T, P[mask])
        norms = np.linalg.norm(delta, axis=1)
        per_instance[name] = float(1e3 * np.median(norms))
        held_norms.append(norms)
        held_local.append(np.array([f.T @ d for f, d in zip(np.array(frames)[mask], delta)]))
        held_weights.append(W[mask])
        held_lateral.append(np.linalg.norm(
            delta - np.einsum("ij,ij->i", delta, R[mask])[:, None] * R[mask], axis=1))
    norms = np.concatenate(held_norms)
    local = np.concatenate(held_local)
    weights = np.concatenate(held_weights)
    lateral = np.concatenate(held_lateral)
    return {
        "lateral_rms_mm": float(1e3 * _weighted_rms(lateral, weights)),
        "rms_mm": float(1e3 * _weighted_rms(norms, weights)),
        "median_mm": float(1e3 * np.median(norms)),
        "max_mm": float(1e3 * norms.max()),
        "per_instance_median_mm": per_instance,
        "gripper_frame_rms_mm": {
            axis: float(1e3 * _weighted_rms(local[:, i], weights)) for i, axis in enumerate(AXES)
        },
    }


def spread(P: np.ndarray, W: np.ndarray) -> Dict[str, object]:
    """How much volume the contact points span, per principal axis.

    A rotation is only identifiable from points that span one. Thirteen grasps
    happening in the same 2 cm of workspace means the rigid fit's rotation is
    fitting noise with a very long lever arm; the singular values say so.
    """
    mean = np.average(P, axis=0, weights=W)
    centred = (P - mean) * np.sqrt(W)[:, None]
    s = np.linalg.svd(centred, compute_uv=False) / np.sqrt(W.sum())
    return {
        "centroid_m": [float(v) for v in mean],
        "principal_extent_mm": [float(1e3 * v) for v in s],
        "bbox_mm": [float(1e3 * v) for v in (P.max(axis=0) - P.min(axis=0))],
    }


# --------------------------------------------------------------------------- #
# extrinsics I/O
# --------------------------------------------------------------------------- #
def recorded_extrinsics(records: List[InstanceRecord], cfg) -> Dict[str, np.ndarray]:
    """The camera→robot matrices the recordings were made with, one per camera.

    Read from each recording's own metadata and checked for agreement: the whole
    fit assumes every sample was produced under the same extrinsics, and two
    sessions calibrated differently would otherwise be averaged into one wrong
    correction.
    """
    out: Dict[str, np.ndarray] = {}
    for record in records:
        meta_path = os.path.join(record.recording_dir, cfg.data_layout.metadata)
        if not os.path.isfile(meta_path):
            continue
        meta = np.load(meta_path, allow_pickle=True).item()
        for key, matrix in (meta.get("camera_extrinsics", {}) or {}).items():
            matrix = np.asarray(matrix, dtype=float)
            if key in out and not np.allclose(out[key], matrix, atol=1e-9):
                raise RuntimeError(
                    f"Recordings disagree about the '{key}' extrinsics "
                    f"({record.instance} differs). Calibrate each session separately."
                )
            out[key] = matrix
    return out


def _instance_offset(record: InstanceRecord) -> Tuple[List[float], Dict[str, float]]:
    """Mean (gripper centre - object centre) for one recording, robot and gripper frame."""
    delta = np.array([o.c_gripper - o.p_object for o in record.observations]).mean(axis=0)
    axes = record.observations[0].gripper_frame
    return (
        [float(1e3 * v) for v in delta],
        {axis: float(1e3 * v) for axis, v in zip(AXES, axes.T @ delta)},
    )


def _matrix_to_list(T: np.ndarray) -> List[List[float]]:
    return [[float(v) for v in row] for row in np.asarray(T)]


def _rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def sweep_thresholds(cfg, thresholds) -> None:
    """Refit at each contact threshold and print the table, writing nothing.

    Moving the threshold moves which frame counts as first contact, and so which
    robot configuration each recording contributes. A correction that survives
    the sweep is a property of the setup; one that swings with the threshold is
    a property of the detector.
    """
    model = str(cfg.fit.model)
    print()
    print("  rms columns are lateral (across the viewing ray) — the part this fits;\n"
          "  'total' includes the tracker's depth scatter, which no correction should absorb.")
    print(f"{'threshold':>10}  {'inst':>4}  {'obs':>4}  {'before':>7}  {'total':>7}  "
          f"{'Δt (mm)':>28}  {'in-sample':>9}  {'LOO':>6}")
    for threshold in thresholds:
        trial = OmegaConf.merge(cfg, OmegaConf.create({"contact": {"threshold": float(threshold)}}))
        try:
            records = collect(trial)
            if len(records) < 2:
                raise RuntimeError(f"{len(records)} usable recording(s)")
            P, C, W, R, frames, instances = stack(records)
            T = FITTERS[model](P, C, W, R)
            before = residual_stats(P, C, W, R, frames, instances)
            after = residual_stats(apply(T, P), C, W, R, frames, instances)
            loo = leave_one_instance_out(P, C, W, R, frames, instances, model)
            loo_txt = f"{loo['lateral_rms_mm']:6.1f}" if "lateral_rms_mm" in loo else f"{'n/a':>6}"
            print(f"{threshold:10.4f}  {len(records):4d}  {len(P):4d}  "
                  f"{before['camera_lateral_rms_mm']:7.1f}  {before['rms_mm']:7.1f}  "
                  f"({', '.join(f'{1e3 * v:+8.1f}' for v in T[:3, 3])})  "
                  f"{after['camera_lateral_rms_mm']:9.1f}  {loo_txt}")
        except Exception as e:
            print(f"{threshold:10.4f}  {'-':>4}  {'-':>4}  {str(e)[:70]}")
    print()


def main() -> None:
    cfg = OmegaConf.load(cfg_path)
    logging.info("Config: %s", cfg_path)

    thresholds = cfg.get("sweep", {}).get("thresholds", None)
    if thresholds:
        sweep_thresholds(cfg, [float(t) for t in thresholds])
        return

    records = collect(cfg)
    if len(records) < 2:
        raise RuntimeError(
            f"Only {len(records)} usable recording(s). Nothing to fit — loosen contact.threshold "
            f"or the pose gates, widen pose.search_window, or check that the tracker ran on these "
            f"recordings."
        )

    P, C, W, R, frames, instances = stack(records)

    report: Dict[str, object] = {
        "config_path": cfg_path,
        "contact": {
            "threshold": float(cfg.contact.threshold),
            "window": int(cfg.contact.window),
            "bg_frame": int(cfg.contact.bg_frame),
            "require": str(cfg.contact.require),
            "min_run": int(cfg.contact.min_run),
        },
        "aggregate": str(cfg.pose.get("aggregate", "first")),
        "n_instances": len(records),
        "n_observations": len(P),
        "instances": [
            {
                "instance": r.instance,
                "recording_dir": r.recording_dir,
                "contact_frame": r.contact_frame,
                "first_left_contact_frame": r.left_contact_frame,
                "first_right_contact_frame": r.right_contact_frame,
                "n_observations": len(r.observations),
                "pose_frames": [o.frame for o in r.observations],
                "pose_key": r.observations[0].pose_key,
                "median_fitness": float(np.median([o.fitness for o in r.observations])),
                "median_icp_rmse": float(np.median([o.rmse for o in r.observations])),
                "median_gripper_width_mm": float(
                    1e3 * np.median([o.gripper_width_m for o in r.observations])
                ),
                "object_centre_robot_m": [float(v) for v in r.observations[0].p_object],
                "gripper_centre_robot_m": [float(v) for v in r.observations[0].c_gripper],
                "mean_offset_robot_mm": _instance_offset(r)[0],
                "mean_offset_gripper_mm": _instance_offset(r)[1],
                "kinematics_check": r.kinematics_check,
                "notes": r.notes,
            }
            for r in records
        ],
        "geometry": spread(P, W),
        "before": residual_stats(P, C, W, R, frames, instances),
        "fits": {},
    }

    for model, fitter in FITTERS.items():
        T = fitter(P, C, W, R)
        report["fits"][model] = {
            "delta_T_robot": _matrix_to_list(T),
            "translation_mm": [float(1e3 * v) for v in T[:3, 3]],
            "rotation_deg": _rotation_angle_deg(T[:3, :3]),
            "in_sample": residual_stats(apply(T, P), C, W, R, frames, instances),
            "leave_one_instance_out": leave_one_instance_out(P, C, W, R, frames, instances, model),
        }

    chosen = str(cfg.fit.model)
    if chosen not in FITTERS:
        raise ValueError(f"fit.model must be one of {list(FITTERS)}, got {chosen!r}")
    delta = np.array(report["fits"][chosen]["delta_T_robot"])
    report["chosen_model"] = chosen
    report["delta_T_robot_applied"] = _matrix_to_list(delta)

    extrinsics = recorded_extrinsics(records, cfg)
    out_dir = str(cfg.output.dir)
    os.makedirs(out_dir, exist_ok=True)

    corrected: Dict[str, object] = {}
    for key in list(cfg.pose["keys"]):
        if key not in extrinsics:
            logging.warning("No recorded extrinsics for '%s'; not writing a corrected matrix.", key)
            continue
        new_matrix = delta @ extrinsics[key]
        path = os.path.join(out_dir, f"{cfg.output.prefix}{key}.npy")
        if cfg.output.write_extrinsics:
            np.save(path, new_matrix)
            logging.info("Wrote corrected extrinsics: %s", path)
        corrected[key] = {
            "path": path if cfg.output.write_extrinsics else None,
            "original": _matrix_to_list(extrinsics[key]),
            "corrected": _matrix_to_list(new_matrix),
        }
    report["extrinsics"] = corrected

    report_path = os.path.join(out_dir, cfg.output.report)
    OmegaConf.save(OmegaConf.create(report), report_path)
    logging.info("Wrote report: %s", report_path)
    _print_summary(report)


def _print_summary(report: Dict[str, object]) -> None:
    before = report["before"]
    print()
    print(f"first-contact calibration — {report['n_instances']} instances, "
          f"{report['n_observations']} observations ({report['aggregate']})")
    print("  object-centre spread (principal extents, mm): "
          + ", ".join(f"{v:.0f}" for v in report["geometry"]["principal_extent_mm"]))
    print(f"  uncorrected offset: rms {before['rms_mm']:.1f} mm, median {before['median_mm']:.1f} mm, "
          f"max {before['max_mm']:.1f} mm")
    print("  uncorrected mean offset, gripper frame (mm): "
          + ", ".join(f"{k} {v:+.1f}" for k, v in before["gripper_frame_mean_mm"].items()))
    print(f"  along the camera ray: mean {before['camera_axial_mean_mm']:+.1f} mm, "
          f"rms {before['camera_axial_rms_mm']:.1f} mm (tracker depth — not extrinsics)")
    print(f"  across the camera ray: mean {before['camera_lateral_mean_mm']:.1f} mm, "
          f"rms {before['camera_lateral_rms_mm']:.1f} mm (the correctable part)")
    checks = [i["kinematics_check"] for i in report["instances"] if i["kinematics_check"]]
    if checks:
        print("  MuJoCo gripper centre vs. robot-reported TCP: "
              f"{np.mean([c['mean_distance_mm'] for c in checks]):.1f} mm mean "
              "(the kinematic floor of this fit)")
    print("  per-instance median offset (mm): "
          + ", ".join(f"{k.split('_')[-1]}:{v:.0f}" for k, v in before["per_instance_median_mm"].items()))
    print()
    for model, fit in report["fits"].items():
        loo = fit["leave_one_instance_out"]
        loo_txt = (f"{loo['rms_mm']:.1f} mm (lateral {loo['lateral_rms_mm']:.1f})"
                   if "rms_mm" in loo else str(loo.get("note", "n/a")))
        mark = "  <- written out" if model == report["chosen_model"] else ""
        print(f"  {model:20s} Δt = ({', '.join(f'{v:+.1f}' for v in fit['translation_mm'])}) mm, "
              f"Δrot = {fit['rotation_deg']:.2f}°{mark}")
        print(f"                       in-sample rms {fit['in_sample']['rms_mm']:.1f} mm "
              f"(lateral {fit['in_sample']['camera_lateral_rms_mm']:.1f}) | "
              f"leave-one-instance-out rms {loo_txt}")
    print()


if __name__ == "__main__":
    main()
