import math
import numpy as np


def calculate_intrinsic_matrix(cam_fovy: float, resolution: np.ndarray) -> np.ndarray:
    """
    Compute the intrinsic camera matrix based on field of view and image resolution.

    Args:
        cam_fovy: Field of view in the y direction (degrees).
        resolution: [width, height] as numpy array.

    Returns:
        3x3 intrinsic matrix. Note: fx is negated (MuJoCo convention).
    """
    fy = fx = 0.5 / math.tan(cam_fovy * math.pi / 360.0) * resolution[1]
    cx, cy = resolution[0] / 2, resolution[1] / 2
    return np.array([[-fx, 0, cx], [0, fy, cy], [0, 0, 1]])
