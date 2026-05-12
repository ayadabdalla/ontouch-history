"""Shared fixtures for the ontouch test suite."""
import numpy as np
import pytest


# ── image fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def rgb_frame():
    """240×320 uint8 BGR frame — representative sensor output."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)


@pytest.fixture
def gray_frame():
    """240×320 uint8 single-channel frame."""
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (240, 320), dtype=np.uint8)


@pytest.fixture
def depth_frame():
    """240×320 float32 depth map in metres (0.3 – 1.5 m range)."""
    rng = np.random.default_rng(2)
    return rng.uniform(0.3, 1.5, (240, 320)).astype(np.float32)


@pytest.fixture
def binary_mask():
    """240×320 binary mask — centre 120×160 region is active."""
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[60:180, 80:240] = 1
    return mask


# ── transform fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def identity_transform():
    return np.eye(4, dtype=np.float64)


@pytest.fixture
def rigid_transform():
    """A known 4×4 rigid transform (90° rotation around Z + translation)."""
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_euler("z", 90, degrees=True).as_matrix()
    t = np.array([0.1, 0.2, 0.3])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T
