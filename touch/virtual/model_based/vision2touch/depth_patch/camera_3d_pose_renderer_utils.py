import numpy as np
from touch.virtual.model_based.vision2touch.depth_patch.math_renderer_utils import rmat_to_quat_wxyz
import logging

try:
    from perception.base import ObjectPoseResult as _ObjectPoseResult
except ImportError:
    _ObjectPoseResult = None


def parse_orbbec_pose(payload, CAMERA_TO_WORLD):
    """
    if camera to world is none, assume input is already in world frame
    """
    val = payload
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        if len(val) == 2: # maybe [T, {fitness:..., success:..., ...}]
            T = np.asarray(val[0])
            if T.shape == (4, 4):
                if CAMERA_TO_WORLD is None:
                    Tw = T
                else:
                    Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
            else:
                logging.warning("orbbec[0] not 4x4 (shape %s); skipping", getattr(T, "shape", None))
                return None, None
        try: # maybe directly a 4x4 array
            T = np.asarray(val)
            if T.shape == (4, 4):
                if CAMERA_TO_WORLD is None:
                    Tw = T
                else:                    
                    Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
        except Exception:
            pass

    if isinstance(val, dict):
        if "T" in val:
            T = np.asarray(val["T"])
        elif "pose" in val:
            T = np.asarray(val["pose"])
        elif "pos" in val and "quat" in val:
            pos = np.asarray(val["pos"]).reshape(3)
            q   = np.asarray(val["quat"]).reshape(4)  # assume wxyz
            return pos, q
        else:
            return None, None

        if T.shape == (4, 4):
            if CAMERA_TO_WORLD is None:
                Tw = T
            else:
                Tw = CAMERA_TO_WORLD @ T
            R, t = Tw[:3, :3], Tw[:3, 3]
            return t, rmat_to_quat_wxyz(R)
        return None, None

    T = np.asarray(val) # not a list/tuple/dict, or np.ndarray of objects try to parse directly as array
    if T.shape == (4, 4):
        if CAMERA_TO_WORLD is None:
            Tw = T
        else:
            Tw = CAMERA_TO_WORLD @ T
        R, t = Tw[:3, :3], Tw[:3, 3]
        return t, rmat_to_quat_wxyz(R)

    return None, None

def load_sam3d_object_poses(npy_path, cam_keys, camera_to_world: None):
    """
    Returns:
        poses_by_key[key][t] = (p, q, fitness, meta)
        T = number of frames (dense timeline length)
    """

    poses_by_key = {k: [] for k in cam_keys}

    try:
        recon = np.load(npy_path, allow_pickle=True)
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        return poses_by_key, 0

    # SAM3D output is stored as a dict: frame_index -> output
    try:
        sam_dict = recon.item()
    except Exception:
        logging.warning("Recon file is not a SAM3D dict.")
        return poses_by_key, 0

    # ---- convert frame keys to int safely ----
    frame_map = {}
    for k, v in sam_dict.items():
        try:
            frame_map[int(k)] = v
        except Exception:
            continue

    if not frame_map:
        logging.warning("No valid SAM3D frames found.")
        return poses_by_key, 0

    max_frame = max(frame_map.keys())

    # ---- build dense timeline with None for missing frames ----
    for t in range(max_frame + 1):
        entry = frame_map.get(t, None)

        for key in cam_keys:
            # defaults: NO POSE for this frame
            p = None
            q = None
            fitness = float("nan")
            meta = {"success":False} 

            # SAM3D pose exists for this frame
            if entry is not None and isinstance(entry, dict):
                if "pose_matrix" in entry:
                    payload = {
                        "T": entry["pose_matrix"],
                        "fitness": -1.0, # dummy fitness
                        "success": False, # dummy success
                    }

                    p, q = parse_orbbec_pose(payload, camera_to_world) # TODO: orbbec format

                    if p is not None and q is not None:
                        meta = {"success": True} # mark success if pose parsed

            poses_by_key[key].append((p, q, fitness, meta))

    T = max((len(v) for v in poses_by_key.values()), default=0) # length of longest object trajectory per key(camera)

    logging.info(
        "Loaded SAM3D recon poses (frames=%d, keys=%s)",
        T,
        list(poses_by_key.keys())
    )

    return poses_by_key, T

def load_threed_object_poses(npy_path, cam_keys, camera_to_world, extrinsics_override=None):

    """
    poses_by_key[key][t] = (p, q, fitness, meta_dict)
    T = max frames

    ``extrinsics_override`` — ``{cam_key: 4x4 cam->robot}``. For a camera listed
    there, the robot-frame pose is **rebuilt** as ``E_new @ pose_matrix`` and the
    stored ``T_robot_from_cad`` is discarded.

    That stored matrix is ``E_old @ T_cam_from_cad``, frozen at tracking time with
    whatever hand-eye calibration was in the recording's metadata. Re-tracking a
    recording to change ``E`` costs hours and changes the poses themselves, which
    is the wrong knob: the camera-frame pose is what the tracker actually measured
    and it is still right. So the substitution happens here, at load time, from
    ``pose_matrix`` — the camera-frame pose every ObjectPoseInterface is
    contractually required to return. Nothing is inverted and ``E_old`` is never
    consulted, so the result cannot drift with how badly the old calibration was
    wrong; the override is absolute, not a delta.

    Poses stored in a legacy shape (no ObjectPoseResult, no ``T_robot_from_cad``)
    are camera-frame already, so for those the override simply takes the place of
    ``camera_to_world``.

    Overridden poses carry ``extrinsics_overridden: True`` in their meta, and the
    displacement the substitution caused is logged per camera — a correction that
    moves nothing means the override matched what was already baked in.
    """
    poses_by_key = {k: [] for k in cam_keys}
    try:
        recon = np.load(npy_path, allow_pickle=True)
        n = len(recon)
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        return poses_by_key, 0

    overrides = {k: np.asarray(v, dtype=float) for k, v in (extrinsics_override or {}).items()}
    for k, E in overrides.items():
        if E.shape != (4, 4):
            raise ValueError(f"extrinsics_override['{k}'] must be 4x4, got {E.shape}")
    shifts = {k: [] for k in overrides}

    for i in range(n):
        entry = recon[i]
        for k in cam_keys:
            p = q = None
            fitness = float("nan")
            meta = {}
            override = overrides.get(k)
            to_robot = camera_to_world if override is None else override
            payload = entry.get(k, None) if isinstance(entry, dict) else None
            try:
                # ObjectPoseResult from the online controller or _write_threed_object_poses
                if _ObjectPoseResult is not None and isinstance(payload, _ObjectPoseResult):
                    T = payload.pose_matrix # object pose in camera frame
                    extras = payload.extras or {}
                    if override is not None:
                        stored = extras.get("T_robot_from_cad")
                        T = override @ T  # rebuilt in robot frame, old extrinsics discarded
                        if stored is not None:
                            shifts[k].append(float(np.linalg.norm(
                                np.asarray(stored)[:3, 3] - T[:3, 3])))
                    elif "T_robot_from_cad" in extras:
                        T = extras["T_robot_from_cad"] # object pose in robot frame
                    elif camera_to_world is not None:
                        T = camera_to_world @ T
                    if T.shape == (4, 4):
                        R, t = T[:3, :3], T[:3, 3]
                        U, _, Vt = np.linalg.svd(R)
                        p = t
                        q = rmat_to_quat_wxyz(U @ Vt)
                        fitness = float(extras.get("fitness", float("nan")))
                        meta = {
                            "fitness":           fitness,
                            "rmse":              float(extras.get("icp_rmse", float("nan"))),
                            "success":           True,
                            "pca_scale_matrix":  extras.get("pca_scale_matrix", np.eye(3)),
                            "mesh_scale_scalar": extras.get("mesh_scale_scalar", 1.0),
                            # nan when the tracker did not record it (older ICP runs);
                            # the mask-IoU gate treats nan as "unknown, do not reject".
                            "mask_iou":          float(extras.get("mask_iou", float("nan"))),
                            # "icp" | "foundationpose" | "unknown" (pre-dates the field).
                            "tracker":           str(extras.get("tracker", "unknown")),
                        }
                        if "mode_used" in extras:
                            meta["mode_used"] = str(extras["mode_used"])
                        if "gate_ok" in extras:
                            meta["gate_ok"] = bool(extras["gate_ok"])
                        # After the wholesale `meta = {...}` above, not before it.
                        if override is not None:
                            meta["extrinsics_overridden"] = True

                # Legacy payloads below hold the camera-frame pose and no
                # T_robot_from_cad, so an override is simply the transform that
                # takes them to the robot frame — no discarding to do.
                # expected: [T_4x4, {fitness:..., success:..., ...}]
                elif isinstance(payload, (list, tuple)) and len(payload) == 2 and isinstance(payload[1], dict):
                    raw_pose, info = payload
                    meta = dict(info)
                    try:
                        fitness = float(info.get("fitness", float("nan")))
                    except Exception:
                        fitness = float("nan")
                    p, q = parse_orbbec_pose(raw_pose, to_robot)
                    if override is not None:
                        meta["extrinsics_overridden"] = True

                elif isinstance(payload, dict):
                    # allow {"T":..., "fitness":..., ...}
                    meta = {kk: vv for kk, vv in payload.items() if kk not in ("T", "pose", "pos", "quat")}
                    if "fitness" in payload:
                        try:
                            fitness = float(payload["fitness"])
                        except Exception:
                            fitness = float("nan")
                    p, q = parse_orbbec_pose(payload, to_robot)
                    if override is not None:
                        meta["extrinsics_overridden"] = True

                elif payload is not None:
                    p, q = parse_orbbec_pose(payload, to_robot)
                    if override is not None:
                        meta["extrinsics_overridden"] = True

            except Exception as e:
                logging.debug("Pose parse failed for key '%s' at frame %d: %s", k, i, e)

            poses_by_key[k].append((p, q, fitness, meta))

    T = max((len(v) for v in poses_by_key.values()), default=0)

    # optional sanity
    for k, seq in poses_by_key.items():
        valid = [pqfm for pqfm in seq if pqfm[0] is not None]
        if len(valid) >= 2:
            diffs = [np.linalg.norm(valid[i][0] - valid[i-1][0]) for i in range(1, len(valid))]
            if np.max(diffs) < 1e-6:
                logging.warning("Poses for '%s' appear constant (max Δpos < 1e-6).", k)
    for k, moved in shifts.items():
        if moved:
            logging.info(
                "Extrinsics override for '%s' moved %d pose(s) by median %.1f mm (max %.1f mm).",
                k, len(moved), 1e3 * float(np.median(moved)), 1e3 * float(np.max(moved)),
            )
        elif k in cam_keys:
            # Either the camera contributed no ObjectPoseResult pose, or none carried
            # a stored T_robot_from_cad to compare against. Both mean the override was
            # applied blind, which is fine but worth saying out loud.
            logging.info("Extrinsics override for '%s' applied; no stored "
                         "T_robot_from_cad to measure the shift against.", k)
    logging.info("Loaded recon keys: %s (frames %d)", list(poses_by_key.keys()), T)
    return poses_by_key, T


def series_is_fully_valid(series):
    return all(p is not None and q is not None for (p, q, _, _) in series)


DEFAULT_DEPTH_INLIER_THRESH_M = 0.01
# Matches the tracker's own min_mask_iou, so the dataset keeps the frames
# FoundationPose itself accepted. Config files are gitignored repo-wide, so
# callers must tolerate a config predating these keys — hence the constants.
DEFAULT_MIN_MASK_IOU = 0.4


def truncated_rmse(fitness, rmse, depth_inlier_thresh_m=DEFAULT_DEPTH_INLIER_THRESH_M):
    """Depth-residual RMSE over *all* observed pixels, non-inliers charged ``depth_inlier_thresh_m``.
    """
    tau = float(depth_inlier_thresh_m)
    f = float(fitness) if fitness is not None else float("nan")
    if not np.isfinite(f) or f <= 0.0:
        return tau
    f = min(f, 1.0)
    r = float(rmse) if rmse is not None else float("nan")
    r = tau if not np.isfinite(r) else min(max(r, 0.0), tau)
    return tau * float(np.sqrt(max(1.0 - f * (1.0 - (r / tau) ** 2), 0.0)))


def pose_rmse_score(fitness, meta, depth_inlier_thresh_m=DEFAULT_DEPTH_INLIER_THRESH_M):
    """``truncated_rmse`` for a ``(fitness, meta)`` pair from ``poses_by_key``."""
    return truncated_rmse(fitness, meta.get("rmse", float("nan")), depth_inlier_thresh_m)


SCORE_TRUNCATED = "truncated"
SCORE_RAW = "raw"


def raw_rmse_score(fitness, meta):
    """Stored inlier RMSE, with tracker failures forced to ``+inf``.

    For the ICP tracker, whose ``tau`` equivalent (``max_corr = fraction x
    obs_extent``) is resolved at runtime and never stored, so
    :func:`truncated_rmse` cannot be evaluated against the threshold that
    actually produced the numbers. A percentile cut on this raw value is a rank
    cut and needs no threshold at all.

    Open3D reports a total registration failure as ``fitness = 0.0`` **and**
    ``inlier_rmse = 0.0`` (empty correspondence set), i.e. a perfect score. That
    is the one thing :func:`truncated_rmse` protects against by mapping
    ``fitness <= 0`` to ``tau``; here it must be handled explicitly, or failures
    sort to the *bottom* and survive every cut.
    """
    f = float(fitness) if fitness is not None else float("nan")
    if not np.isfinite(f) or f <= 0.0:
        return float("inf")
    r = float(meta.get("rmse", float("nan")))
    return r if np.isfinite(r) else float("inf")


def pose_score(fitness, meta, score=SCORE_TRUNCATED,
               depth_inlier_thresh_m=DEFAULT_DEPTH_INLIER_THRESH_M):
    """Dispatch to the scoring function named by ``score``.

    ``SCORE_TRUNCATED`` is the default and the only mode valid for
    FoundationPose output, whose ``depth_inlier_thresh_m`` is recorded in the
    config snapshot beside the poses. ``SCORE_RAW`` exists for trackers that do
    not store their inlier threshold — see :func:`raw_rmse_score`.
    """
    if score == SCORE_RAW:
        return raw_rmse_score(fitness, meta)
    if score != SCORE_TRUNCATED:
        raise ValueError(f"unknown score mode {score!r}; "
                         f"expected {SCORE_TRUNCATED!r} or {SCORE_RAW!r}")
    return pose_rmse_score(fitness, meta, depth_inlier_thresh_m)


def reject_high_rmse_poses(poses_by_key, percentile,
                           depth_inlier_thresh_m=DEFAULT_DEPTH_INLIER_THRESH_M,
                           max_pose_score_m=None,
                           score=SCORE_TRUNCATED):
    """Mark poses whose depth-residual RMSE is too high as missing.

    Scoring
    -------
    Poses are ranked by :func:`truncated_rmse`, never by the raw ``rmse`` the
    tracker stores. That raw value is an RMSE over *inliers only* — residuals
    already known to be below ``tau`` — which makes it unthresholdable three
    ways over: it is bounded by ``tau`` by construction, a total failure has no
    inliers at all and stores ``inf``, and in between the good-to-garbage
    spread is under a factor of three with no gap to cut at (measured
    p1..p99 = 2.6..7.4 mm at ``tau`` = 10 mm; a pose whose surviving residuals
    are effectively uniform lands near ``tau/sqrt(3)`` ≈ 5.8 mm however wrong
    it is). The previous ``isfinite`` guard also skipped the ``inf`` entries
    outright, so every zero-overlap frame — the worst frames there are — passed
    the filter untouched. :func:`truncated_rmse` folds ``fitness`` back in by
    charging every non-inlier the full ``tau``, so a failure scores exactly
    ``tau`` rather than ``inf`` or a flatteringly small number.

    Criteria
    --------
    Either or both may be active; passing neither disables rejection. When both
    are given, the stricter (lower) threshold wins.

    ``max_pose_score_m`` — absolute threshold in metres. Preferred: the score is
    bounded and metric, so one value means the same thing on every camera,
    recording and object, and a recording that tracked badly throughout is
    rejected outright. The cost is that it does not adapt — the value has to be
    chosen against the depth noise of the setup.

    ``percentile`` — per-camera rank cut, kept for continuity with earlier runs.
    It needs no tuning and always produces a defined cut, but it inherits two
    flaws from the score being bounded by ``tau``:

    * No absolute quality floor. The cut is always ``100 - percentile`` % wide
      however well or badly the recording tracked, so a good recording loses
      good frames and a bad one keeps most of its garbage.
    * It degrades to a no-op exactly when it is most needed. ``tau`` is not "a
      very bad score", it is the ceiling: ``fitness = 0`` scores exactly ``tau``
      and nothing can exceed it. Once failures reach ``100 - percentile`` % of a
      camera's poses the top of the sorted scores is all ties at ``tau``, the
      percentile lands on ``tau``, and the strict ``>`` test below rejects
      nothing. Monotonicity inverts with it: at a 30 % failure rate ``p70``
      rejects exactly the 30 % that failed while the stricter-looking ``p75``
      and ``p80`` reject zero. Measured on the apple recordings' orbbec stream
      (>25 % failures), ``percentile=80`` rejected zero frames. A warning is
      logged whenever a percentile cut rejects nothing.

    ``score`` — ``SCORE_TRUNCATED`` (default) scores as described above.
    ``SCORE_RAW`` ranks on the stored inlier RMSE instead, for trackers that do
    not record the inlier threshold their numbers were produced under; see
    :func:`raw_rmse_score`. ``max_pose_score_m`` stays active in both modes and
    is compared against whichever score the mode produces — both are metres,
    but in raw mode the value is an inlier-only RMSE bounded by the tracker's
    own correspondence distance, not by ``tau``, so a threshold tuned for one
    mode does not carry over to the other.

    Effect
    ------
    Rejected entries become ``(None, None, nan, meta)`` with ``success: False``
    and ``rmse_rejected: True`` in ``meta``, so :func:`best_pose_by_rmse` skips
    them while scale metadata (``pca_scale_matrix`` etc.) stays readable.
    Mutates ``poses_by_key`` in place and returns it.
    """
    if percentile is None and max_pose_score_m is None:
        return poses_by_key
    for k, seq in poses_by_key.items():
        all_scores = np.array([
            pose_score(f, m, score, depth_inlier_thresh_m)
            for (p, _q, f, m) in seq if p is not None
        ])
        if len(all_scores) == 0:
            continue
        # In raw mode a tracker failure scores +inf (see raw_rmse_score). Those
        # must not enter the percentile population: they are rejected anyway,
        # and leaving them in shifts the rank cut so it discards good frames to
        # make room. In truncated mode failures score tau — a real, bounded
        # value that belongs in the distribution — so nothing is dropped.
        scores = all_scores[np.isfinite(all_scores)] if score == SCORE_RAW else all_scores
        if len(scores) == 0:
            logging.warning("No pose for '%s' has a usable %s score — skipping.", k, score)
            continue
        thresholds = []
        if percentile is not None:
            thresholds.append(float(np.percentile(scores, float(percentile))))
        if max_pose_score_m is not None:
            thresholds.append(float(max_pose_score_m))
        threshold = min(thresholds)
        n_rejected = 0
        for t, (p, q, f, m) in enumerate(seq):
            if p is None:
                continue
            if pose_score(f, m, score, depth_inlier_thresh_m) > threshold:
                seq[t] = (None, None, float("nan"),
                          {**m, "success": False, "rmse_rejected": True})
                n_rejected += 1
        logging.info(
            "%s-RMSE threshold for '%s': %.2f mm — rejected %d/%d valid frames "
            "(%d excluded from the cut as failures).",
            score.capitalize(), k, threshold * 1e3, n_rejected, len(all_scores),
            len(all_scores) - len(scores),
        )
        if percentile is not None and not n_rejected:
            logging.warning(
                "Percentile p%g rejected nothing for '%s' — the score is saturated at "
                "tau, i.e. failures already exceed %g%% of this camera's poses. "
                "Use max_pose_score_m for an absolute floor.",
                float(percentile), k, 100.0 - float(percentile),
            )
    return poses_by_key

def first_pose_scale(poses_by_key, keys):
    """Return (pca_scale_matrix, mesh_scale_scalar) from the first valid pose.

    The scale is a per-recording constant written into every pose's extras, so
    the first pose that carries it speaks for the whole trajectory. Falls back
    to (identity, 1.0) — and logs — when no pose has it.
    """
    for key in keys:
        for p, _q, _f, meta in poses_by_key.get(key, []):
            if p is not None and "pca_scale_matrix" in meta:
                pca_scale_matrix = np.asarray(meta["pca_scale_matrix"])
                mesh_scale_scalar = float(meta.get("mesh_scale_scalar", 1.0))
                logging.info(
                    "pca_scale_matrix (det=%.4f) mesh_scale=%.4g from key '%s'\n%s",
                    np.linalg.det(pca_scale_matrix), mesh_scale_scalar, key,
                    np.array2string(pca_scale_matrix, precision=4, suppress_small=True),
                )
                return pca_scale_matrix, mesh_scale_scalar
    logging.warning("No pca_scale_matrix in pose meta; using identity scale.")
    return np.eye(3), 1.0


def best_pose_by_rmse(poses_by_key, keys, t, min_fitness=0.0, min_mask_iou=0.0,
                      depth_inlier_thresh_m=DEFAULT_DEPTH_INLIER_THRESH_M,
                      score=SCORE_TRUNCATED):
    """Return the candidate with the lowest truncated RMSE among those passing
    the fitness and mask-IoU gates.

    Selection logic:
      1. Collect all keys that have a valid pose (p, q not None) at time t.
      2. Keep only candidates whose fitness >= min_fitness and whose
         mask_iou >= min_mask_iou. A pose with no recorded mask_iou (older ICP
         runs) is treated as unknown and passes the IoU gate.
      3. Among the surviving candidates pick the one with the lowest
         :func:`pose_score` under ``score``. Ties are broken by highest fitness.
      4. If no candidate passes both gates, return a null result.

    ``score`` selects the ranking metric — ``SCORE_TRUNCATED`` (default, and the
    only correct choice for FoundationPose) or ``SCORE_RAW``. In raw mode a
    tracker failure scores ``+inf`` and is dropped outright rather than ranked,
    since Open3D reports such a frame as ``rmse = 0.0``, which would otherwise
    rank best. The caveat below about raw ranking still holds and is the reason
    raw mode exists only for trackers that cannot supply their ``tau``.

    Ranking on the raw stored ``rmse`` favoured whichever camera explained the
    *least* of the object, since that value ignores everything the pose missed.

    ``mask_iou`` gates rather than ranks. It is the only stored signal that sees
    a pose locked onto the wrong surface at a plausible depth — fitness and RMSE
    both score depth residuals over the observed mask and are blind to mesh
    rendered into free space. But *ranking* on it is measurably worse than
    ranking on the truncated RMSE (evaluated on the apple recordings by
    frame-to-frame continuity of the selected trajectory, a metric independent
    of both scores): gate-on-IoU/rank-on-RMSE gives 11.0% of consecutive frames
    jumping >10 mm, against 15.0% when IoU also does the ranking.

    The chosen candidate's meta is returned with ``pose_score_m`` (the value
    it was ranked on) and ``score_mode`` (which metric that was) added.
    """
    candidates = []
    for k in keys:
        seq = poses_by_key.get(k, [])
        if not seq or t >= len(seq):
            continue
        p, q, f, meta = seq[t]
        if p is None or q is None:
            continue
        fitness = f if np.isfinite(f) else -np.inf
        if fitness < min_fitness:
            continue
        mask_iou = float(meta.get("mask_iou", float("nan")))
        if np.isfinite(mask_iou) and mask_iou < min_mask_iou:
            continue
        value = pose_score(f, meta, score, depth_inlier_thresh_m)
        if not np.isfinite(value):   # raw mode: tracker failure, never selectable
            continue
        candidates.append((value, -fitness, k, p, q, f, meta))  # -fitness for tie-break ascending sort

    if not candidates:
        return (None, None, None, float("nan"), {})

    candidates.sort(key=lambda x: (x[0], x[1]))  # ascending score, then ascending -fitness
    best_value, _, k, p, q, f, meta = candidates[0]
    # pose_score_m is whatever metric `score` selected — truncated RMSE or the
    # stored inlier RMSE. `score_mode` records which, so the number is never
    # read as the wrong quantity.
    return (k, p, q, f, {**meta, "pose_score_m": best_value, "score_mode": score})
