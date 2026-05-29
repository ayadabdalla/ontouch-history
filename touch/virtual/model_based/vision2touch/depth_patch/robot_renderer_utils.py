import numpy as np
import logging
import mujoco as mj
# ------------------ utils ------------------
def ensure_Tx7(a):
    a = np.asarray(a)
    if a.ndim == 1:
        assert a.size % 7 == 0, "Flat joint array size not divisible by 7."
        a = a.reshape(-1,7)
    if a.shape[1] > 7:
        a = a[:, :7]
    if a.shape[1] < 7:
        raise ValueError(f"Need 7 joints, got {a.shape}.")
    return a

def get_joint_addr_by_names(model, names):
    idx = []
    for n in names:
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)
        if jid < 0: raise KeyError(f"Joint '{n}' not found.")
        if model.jnt_type[jid] != mj.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint '{n}' is not hinge.")
        idx.append(model.jnt_qposadr[jid])
    return idx

def choose_arm_mapping(model, MANUAL_NAMES=None):
    for names in ([MANUAL_NAMES] if MANUAL_NAMES else []) + [
        [f"fr3_joint{i}"   for i in range(1,8)],
        [f"fr3_joint{i}_0" for i in range(1,8)],
        [f"panda_joint{i}" for i in range(1,8)],
        [f"franka_joint{i}" for i in range(1,8)],
    ]:
        try:
            idx = get_joint_addr_by_names(model, names)
            logging.info("Using joint order: %s", names)
            return idx, names
        except Exception:
            pass
    # fallback: first 7 hinge joints by qpos address, skip fingers
    names, idx = [], []
    for j in range(model.njnt):
        nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) or ""
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE and not any(s in nm.lower() for s in ("finger","hand","gripper")):
            names.append(nm); idx.append(model.jnt_qposadr[j])
    order = np.argsort(idx)[:7]
    names = [names[i] for i in order]; idx = [idx[i] for i in order]
    logging.warning("Fallback mapping: %s", names)
    return idx, names