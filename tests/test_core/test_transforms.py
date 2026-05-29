import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from core.transforms import (
    rt2hom,
    mat2quat,
    hom2tq,
    qua2mat,
    eulertoquat,
    inverse_transform,
    pos_orn_to_matrix,
    matrix_to_pos_orn,
)


class TestRt2Hom:
    def test_identity(self):
        T = rt2hom(np.eye(3), np.zeros(3))
        np.testing.assert_array_equal(T, np.eye(4))

    def test_translation_stored_correctly(self):
        t = np.array([1.0, 2.0, 3.0])
        T = rt2hom(np.eye(3), t)
        np.testing.assert_array_equal(T[:3, 3], t)

    def test_rotation_stored_correctly(self):
        R = Rot.from_euler("z", 90, degrees=True).as_matrix()
        T = rt2hom(R, np.zeros(3))
        np.testing.assert_allclose(T[:3, :3], R)

    def test_bottom_row(self):
        T = rt2hom(np.eye(3), np.array([1.0, 2.0, 3.0]))
        np.testing.assert_array_equal(T[3], [0, 0, 0, 1])


class TestQuaternionConversions:
    def test_mat2quat_identity(self):
        q = mat2quat(np.eye(3))
        # scipy xyzw convention: identity = [0, 0, 0, 1]
        np.testing.assert_allclose(np.abs(q), [0, 0, 0, 1], atol=1e-7)

    def test_qua2mat_identity(self):
        R = qua2mat(np.array([0.0, 0.0, 0.0, 1.0]))
        np.testing.assert_allclose(R, np.eye(3), atol=1e-7)

    def test_round_trip(self):
        R_orig = Rot.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
        q = mat2quat(R_orig)
        R_back = qua2mat(q)
        np.testing.assert_allclose(R_back, R_orig, atol=1e-7)


class TestHom2TQ:
    def test_extracts_translation(self, rigid_transform):
        t, _ = hom2tq(rigid_transform)
        np.testing.assert_allclose(t, rigid_transform[:3, 3])

    def test_extracts_rotation_as_quat(self, rigid_transform):
        _, q = hom2tq(rigid_transform)
        R_back = qua2mat(q)
        np.testing.assert_allclose(R_back, rigid_transform[:3, :3], atol=1e-7)


class TestInverseTransform:
    def test_identity_inverse(self):
        inv = inverse_transform(np.eye(4))
        np.testing.assert_allclose(inv, np.eye(4), atol=1e-10)

    def test_T_times_inv_is_identity(self, rigid_transform):
        inv = inverse_transform(rigid_transform)
        result = rigid_transform @ inv
        np.testing.assert_allclose(result, np.eye(4), atol=1e-10)

    def test_pure_translation_inverse(self):
        T = np.eye(4)
        T[:3, 3] = [1.0, 2.0, 3.0]
        inv = inverse_transform(T)
        np.testing.assert_allclose(inv[:3, 3], [-1.0, -2.0, -3.0], atol=1e-10)


class TestPosOrnRoundTrip:
    def test_identity(self):
        T = pos_orn_to_matrix([0, 0, 0], [0, 0, 0, 1])
        np.testing.assert_allclose(T, np.eye(4), atol=1e-7)

    def test_round_trip(self, rigid_transform):
        pos, orn = matrix_to_pos_orn(rigid_transform)
        T_back = pos_orn_to_matrix(pos, orn)
        np.testing.assert_allclose(T_back, rigid_transform, atol=1e-7)

    def test_translation_preserved(self):
        t = [0.5, -0.3, 1.2]
        T = pos_orn_to_matrix(t, [0, 0, 0, 1])
        np.testing.assert_allclose(T[:3, 3], t, atol=1e-7)


class TestEulerToQuat:
    def test_zero_rotation(self):
        q = eulertoquat([0.0, 0.0, 0.0])
        np.testing.assert_allclose(np.abs(q[3]), 1.0, atol=1e-7)

    def test_known_rotation(self):
        q = eulertoquat([0.0, 0.0, np.pi / 2])
        R = qua2mat(q)
        expected = Rot.from_euler("xyz", [0, 0, np.pi / 2]).as_matrix()
        np.testing.assert_allclose(R, expected, atol=1e-6)
