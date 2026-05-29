import os
import numpy as np
import logging
import glob
import mujoco as mj
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import recording_root_from_traj

# ------------------ gripper helpers ------------------

def load_gripper_width_series(gripper_dir: str):
    """
    Load a time series of gripper widths from:
      - {gripper_dir}/widths.npy (shape [T] or [T,1])
      - {gripper_dir}/*.npy (each scalar or [1] -> stacked by filename sort)
      - {gripper_dir}/widths.csv|.txt (one value per line)
    Returns float array shape [T], dtype=float.
    """
    gdir = gripper_dir
    if not os.path.isdir(gdir):
        raise FileNotFoundError(f"Gripper widths directory not found: {gdir}")

    # 1) widths.npy
    npy_file = os.path.join(gdir, "gripper_widths.npy")

    if os.path.isfile(npy_file):
        arr = np.load(npy_file, allow_pickle=True)
        arr = np.asarray(arr, dtype=float).reshape(-1)
        logging.info("Loaded gripper widths from %s (T=%d).", npy_file, arr.shape[0])
        return arr

    # 2) many *.npy
    npys = sorted(glob.glob(os.path.join(gdir, "*.npy")))
    if npys:
        vals = []
        for f in npys:
            v = np.load(f, allow_pickle=True)
            v = np.asarray(v, dtype=float).reshape(-1)
            if v.size == 0:
                continue
            if v.size > 1:
                logging.warning("File %s has multiple values; using first.", f)
            vals.append(float(v[0]))
        if vals:
            arr = np.asarray(vals, dtype=float)
            logging.info("Loaded %d gripper width samples from *.npy in %s.", arr.size, gdir)
            return arr

    # 3) CSV/TXT
    for base in ["widths.csv", "widths.txt"]:
        f = os.path.join(gdir, base)
        if os.path.isfile(f):
            try:
                vals = []
                with open(f, "r") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        vals.append(float(line.split(",")[0]))
                arr = np.asarray(vals, dtype=float)
                logging.info("Loaded gripper widths from %s (T=%d).", f, arr.size)
                return arr
            except Exception as e:
                logging.warning("Failed reading %s: %s", f, e)

    raise RuntimeError(f"No usable gripper widths found in {gdir}")

def detect_ctrl_range(model, act_id):
    lo, hi = model.actuator_ctrlrange[act_id]
    if not np.isfinite(lo): lo = 0.0
    if not np.isfinite(hi): hi = 255.0
    return float(lo), float(hi)

def width_to_ctrl(width_series, lo, hi, GRIPPER_MIN_WIDTH_M=0.0, GRIPPER_MAX_WIDTH_M=0.13):
    """
    Convert gripper widths to actuator ctrl within [lo, hi].

    Cases:
      - Normalized [0..1]: scale directly to [lo, hi].
      - Command-like (max > 3): clamp to [lo, hi].
      - Otherwise (meters): map [GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M] -> [lo, hi].
    """
    w = np.asarray(width_series, dtype=float).reshape(-1)
    if w.size == 0:
        return None

    wmin, wmax = np.nanmin(w), np.nanmax(w)

    # Raw command-like (e.g., 0..255)
    if wmax > 3.0:
        u = np.clip(w, lo, hi)
        logging.info("Treating gripper series as raw commands; clamped to [%.3f, %.3f].", lo, hi)
        return u

    # Meters -> command
    w_clamped = np.clip(w, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M)
    u = (w_clamped - GRIPPER_MIN_WIDTH_M) / max(1e-9, (GRIPPER_MAX_WIDTH_M - GRIPPER_MIN_WIDTH_M))
    u = lo + u * (hi - lo)
    logging.info("Converted widths [m] to command using [%.3f, %.3f] -> [%.3f, %.3f].",
                 GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M, lo, hi)
    return u


def find_gripper_actuator(model):
    """Prefer actuator named 'actuator8_0'; otherwise find any actuator attached to tendon 'split_0'."""
    # 1) by explicit name
    act_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, "actuator8_0")
    if act_id >= 0:
        logging.info("Using gripper actuator 'actuator8_0' (id=%d).", act_id)
        return act_id

    # 2) by tendon name
    tend_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TENDON, "split_0")
    if tend_id >= 0:
        # Walk actuators whose transmission is tendon and match trnid
        for a in range(model.nu):
            trntype = model.actuator_trntype[a]
            if trntype == mj.mjtTrn.mjTRN_TENDON:
                trnid = model.actuator_trnid[a, 0]
                if int(trnid) == int(tend_id):
                    logging.info("Using gripper actuator id=%d attached to tendon 'split_0'.", a)
                    return a

    logging.warning("No gripper actuator found ('actuator8_0' or tendon 'split_0').")
    return None