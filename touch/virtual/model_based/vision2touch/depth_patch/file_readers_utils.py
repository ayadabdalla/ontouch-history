import logging
import os

import numpy as np


def load_depth_inlier_thresh(threed_object_dir: str, default: float = 0.01) -> float:
    """Read ``foundationpose.depth_inlier_thresh_m`` from the tracker config
    saved next to the poses.

    The truncated-RMSE score is only meaningful against the same tau the
    tracker used to classify inliers, and the offline tracker snapshots its
    config to ``<threed_object_dir>/foundationpose_config.yaml``. Falls back to
    ``default`` (and logs) for recordings tracked before that snapshot existed.
    """
    cfg_path = os.path.join(threed_object_dir, "foundationpose_config.yaml")
    if os.path.isfile(cfg_path):
        try:
            from omegaconf import OmegaConf
            value = OmegaConf.load(cfg_path).get("foundationpose", {}).get(
                "depth_inlier_thresh_m", None
            )
            if value is not None:
                return float(value)
        except Exception as e:
            logging.warning("Could not read depth_inlier_thresh_m from %s: %s", cfg_path, e)
    logging.info("No tracker depth_inlier_thresh_m for %s; using %.4g m.",
                 threed_object_dir, default)
    return float(default)


def recording_root_from_traj(traj_path: str) -> str:
    # .../extracted_recording_xxx/robot_joint_states/robot_joint_states.npy -> .../extracted_recording_xxx
    d = os.path.dirname(traj_path)            # robot_joint_states
    root = os.path.dirname(d)                 # extracted_recording_xxx
    return root


def load_cam_to_robot(path: str) -> np.ndarray:
    """Load a 4×4 camera-to-robot matrix from a .npy or .npz file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        mat = np.load(path)
    elif ext == ".npz":
        d = np.load(path, allow_pickle=True)
        mat = None
        for key in ("cam_to_robot", "T_cam_to_robot", "T", "matrix", "transform"):
            if key in d:
                mat = d[key]
                break
        if mat is None:
            raise KeyError(f"None of the expected keys found in {path}: {list(d.keys())}")
    else:
        raise ValueError(f"Unsupported cam-to-robot file extension: {ext}")
    mat = np.asarray(mat)
    if mat.shape != (4, 4):
        raise ValueError(f"cam_to_robot must be (4,4), got {mat.shape}")
    return mat