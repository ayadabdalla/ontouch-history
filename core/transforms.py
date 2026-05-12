import numpy as np
from scipy.spatial.transform import Rotation as R


def rt2hom(R, t):
    """Convert rotation matrix and translation vector to homogeneous transformation matrix."""
    hom = np.eye(4)
    hom[:3, :3] = R
    hom[:3, 3] = t
    return hom

def mat2quat(mat):
    """Convert rotation matrix to quaternion."""
    return R.from_matrix(mat).as_quat()


def hom2tq(mat):
    return mat[:3, 3], R.from_matrix(mat[:3, :3]).as_quat()


def qua2mat(quat):
    """Convert quaternion to rotation matrix."""
    return R.from_quat(quat).as_matrix()


def np_quat_to_scipy_quat(quat):
    """wxyz to xyzw"""
    return np.array([quat.x, quat.y, quat.z, quat.w])


def eulertoquat(xyz):
    rotation = R.from_euler('xyz', xyz)
    quaternion = rotation.as_quat()
    return quaternion


def inverse_transform(tf):
    inv = np.eye(4)
    inv[:3, :3] = tf[:3, :3].T
    inv[:3, 3] = -inv[:3, :3].dot(tf[:3, 3])
    return inv


def pos_orn_to_matrix(pos, orn):
    """
    Convert position and orientation (quaternion) to a 4x4 transformation matrix.
    Args:
        pos: array-like of shape (3,) — translation
        orn: array-like of shape (4,) — quaternion (x, y, z, w)
    Returns:
        np.ndarray of shape (4, 4)
    """
    mat = np.eye(4)
    mat[:3, :3] = qua2mat(orn)
    mat[:3, 3] = pos
    return mat


def matrix_to_pos_orn(mat):
    """
    Extract position and orientation (quaternion) from a 4x4 transformation matrix.
    Args:
        mat: np.ndarray of shape (4, 4)
    Returns:
        pos: np.ndarray of shape (3,)
        orn: np.ndarray of shape (4,) — quaternion (x, y, z, w)
    """
    pos = mat[:3, 3]
    orn = mat2quat(mat[:3, :3])
    return pos, orn
