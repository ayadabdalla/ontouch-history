import numpy as np


def parse_pose_from_fci_info(input_str: str) -> np.ndarray:
    """Parse a 4x4 pose matrix from a Franka FCI info string."""
    lines = input_str.strip().split("\n")
    matrix = []
    for line in lines[2:6]:
        row = [float(x) for x in line.split()]
        matrix.append(row)
    return np.array(matrix)
