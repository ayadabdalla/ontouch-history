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

def load_threed_object_poses(npy_path, cam_keys, camera_to_world):

    """
    poses_by_key[key][t] = (p, q, fitness, meta_dict)
    T = max frames
    """
    poses_by_key = {k: [] for k in cam_keys}
    try:
        recon = np.load(npy_path, allow_pickle=True)
        n = len(recon)
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        return poses_by_key, 0

    for i in range(n):
        entry = recon[i]
        for k in cam_keys:
            p = q = None
            fitness = float("nan")
            meta = {}
            payload = entry.get(k, None) if isinstance(entry, dict) else None
            try:
                # ObjectPoseResult from the online controller or _write_threed_object_poses
                if _ObjectPoseResult is not None and isinstance(payload, _ObjectPoseResult):
                    T = payload.pose_matrix
                    extras = payload.extras or {}
                    if "T_robot_from_cad" in extras:
                        T = extras["T_robot_from_cad"]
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
                        }

                # expected: [T_4x4, {fitness:..., success:..., ...}]
                elif isinstance(payload, (list, tuple)) and len(payload) == 2 and isinstance(payload[1], dict):
                    raw_pose, info = payload
                    meta = dict(info)
                    try:
                        fitness = float(info.get("fitness", float("nan")))
                    except Exception:
                        fitness = float("nan")
                    p, q = parse_orbbec_pose(raw_pose, camera_to_world)

                elif isinstance(payload, dict):
                    # allow {"T":..., "fitness":..., ...}
                    meta = {kk: vv for kk, vv in payload.items() if kk not in ("T", "pose", "pos", "quat")}
                    if "fitness" in payload:
                        try:
                            fitness = float(payload["fitness"])
                        except Exception:
                            fitness = float("nan")
                    p, q = parse_orbbec_pose(payload, camera_to_world)

                elif payload is not None:
                    p, q = parse_orbbec_pose(payload, camera_to_world)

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
    logging.info("Loaded recon keys: %s (frames %d)", list(poses_by_key.keys()), T)
    return poses_by_key, T


def series_is_fully_valid(series):
    return all(p is not None and q is not None for (p, q, _, _) in series)


def reject_high_rmse_poses(poses_by_key, percentile):
    """Mark poses whose ICP RMSE exceeds a per-camera percentile as missing.

    The threshold is computed independently for each camera key from the
    finite, positive RMSE values of its own valid poses, so rejection is
    relative to that camera's trajectory quality — a camera that tracked
    poorly overall is not wiped out by a globally tuned threshold.

    Rejected entries become (None, None, nan, meta) with ``success: False``
    and ``rmse_rejected: True`` in meta, so ``best_pose_by_rmse`` skips them
    while scale metadata (pca_scale_matrix etc.) stays readable.
    Mutates ``poses_by_key`` in place and returns it. ``percentile=None``
    disables rejection.
    """
    if percentile is None:
        return poses_by_key
    percentile = float(percentile)
    for k, seq in poses_by_key.items():
        rmses = np.array([
            float(m.get("rmse", float("nan")))
            for (p, _q, _f, m) in seq if p is not None
        ])
        valid = rmses[np.isfinite(rmses) & (rmses > 0.0)]
        if len(valid) == 0:
            continue
        threshold = float(np.percentile(valid, percentile))
        n_rejected = 0
        for t, (p, q, f, m) in enumerate(seq):
            if p is None:
                continue
            rmse = float(m.get("rmse", float("nan")))
            if np.isfinite(rmse) and rmse > threshold:
                seq[t] = (None, None, float("nan"),
                          {**m, "success": False, "rmse_rejected": True})
                n_rejected += 1
        if n_rejected:
            logging.info(
                "RMSE p%g threshold for '%s': %f — rejected %d/%d valid frames.",
                percentile, k, threshold, n_rejected, len(valid),
            )
    return poses_by_key

def best_pose_by_rmse(poses_by_key, keys, t, min_fitness=0.0):
    """Return the candidate with the lowest RMSE among those with fitness >= min_fitness.

    Selection logic:
      1. Collect all keys that have a valid pose (p, q not None) at time t.
      2. Keep only candidates whose fitness >= min_fitness.
      3. Among the surviving candidates pick the one with the lowest RMSE.
         Ties on RMSE are broken by highest fitness.
      4. If no candidate passes the fitness gate, return a null result.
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
        rmse = float(meta.get("rmse", float("inf")))
        if not np.isfinite(rmse):
            rmse = float("inf")
        candidates.append((rmse, -fitness, k, p, q, f, meta))  # -fitness for tie-break ascending sort

    if not candidates:
        return (None, None, None, float("nan"), {})

    candidates.sort(key=lambda x: (x[0], x[1]))  # ascending RMSE, then ascending -fitness
    _, _, k, p, q, f, meta = candidates[0]
    return (k, p, q, f, meta)
