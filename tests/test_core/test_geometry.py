import math
import numpy as np
import pytest

from core.geometry import calculate_intrinsic_matrix


class TestCalculateIntrinsicMatrix:
    def test_principal_point_at_image_centre(self):
        resolution = np.array([640, 480])
        K = calculate_intrinsic_matrix(45.0, resolution)
        assert K[0, 2] == pytest.approx(320.0)
        assert K[1, 2] == pytest.approx(240.0)

    def test_fx_is_negated_mujoco_convention(self):
        K = calculate_intrinsic_matrix(60.0, np.array([640, 480]))
        assert K[0, 0] < 0, "fx should be negated per MuJoCo convention"

    def test_fy_is_positive(self):
        K = calculate_intrinsic_matrix(60.0, np.array([640, 480]))
        assert K[1, 1] > 0

    def test_fx_fy_equal_magnitude(self):
        K = calculate_intrinsic_matrix(45.0, np.array([640, 480]))
        assert abs(K[0, 0]) == pytest.approx(K[1, 1])

    def test_known_fovy_value(self):
        # fy = 0.5 / tan(fovy/2 * pi/180) * height
        fovy, height = 60.0, 480
        expected_fy = 0.5 / math.tan(fovy * math.pi / 360.0) * height
        K = calculate_intrinsic_matrix(fovy, np.array([640, height]))
        assert K[1, 1] == pytest.approx(expected_fy)

    def test_output_shape(self):
        K = calculate_intrinsic_matrix(45.0, np.array([320, 240]))
        assert K.shape == (3, 3)

    def test_homogeneous_bottom_row(self):
        K = calculate_intrinsic_matrix(45.0, np.array([320, 240]))
        np.testing.assert_array_equal(K[2], [0, 0, 1])
