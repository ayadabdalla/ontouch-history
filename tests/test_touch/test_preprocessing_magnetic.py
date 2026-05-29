import numpy as np
import pytest

from touch.preprocessing.magnetic.force_calibration import ForceCalibration
from touch.preprocessing.magnetic.field_normalization import FieldNormalization


class TestForceCalibration:
    def test_no_matrix_returns_input_unchanged(self):
        proc = ForceCalibration()
        raw = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_array_equal(proc.apply(raw), raw)

    def test_identity_matrix_preserves_values(self):
        proc = ForceCalibration()
        proc.set_calibration(np.eye(3))
        raw = np.array([1.0, 2.0, 3.0])
        result = proc.apply(raw)
        np.testing.assert_allclose(result, raw, atol=1e-6)

    def test_known_calibration_matrix(self):
        K = np.array([[2.0, 0.0], [0.0, 3.0]])
        proc = ForceCalibration()
        proc.set_calibration(K)
        raw = np.array([1.0, 1.0])
        result = proc.apply(raw)
        np.testing.assert_allclose(result, [2.0, 3.0], atol=1e-6)

    def test_output_dtype_is_float32(self):
        proc = ForceCalibration()
        proc.set_calibration(np.eye(3))
        result = proc.apply(np.ones(3, dtype=np.float64))
        assert result.dtype == np.float32

    def test_output_shape_matches_matrix_rows(self):
        K = np.ones((6, 3))
        proc = ForceCalibration()
        proc.set_calibration(K)
        result = proc.apply(np.ones(3))
        assert result.shape == (6,)


class TestFieldNormalization:
    def test_no_baseline_normalizes_to_unit(self):
        proc = FieldNormalization()
        raw = np.array([3.0, 4.0, 0.0])
        result = proc.apply(raw)
        np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-6)

    def test_zero_vector_does_not_raise(self):
        proc = FieldNormalization()
        result = proc.apply(np.zeros(3))
        np.testing.assert_array_equal(result, 0.0)

    def test_baseline_subtracted_before_normalization(self):
        proc = FieldNormalization()
        baseline = np.array([1.0, 0.0, 0.0])
        proc.set_baseline(baseline)
        raw = np.array([4.0, 0.0, 0.0])
        result = proc.apply(raw)
        # after subtraction: [3,0,0] → normalized: [1,0,0]
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0], atol=1e-6)

    def test_output_dtype_is_float32(self):
        proc = FieldNormalization()
        result = proc.apply(np.array([1.0, 2.0, 3.0], dtype=np.float64))
        assert result.dtype == np.float32

    def test_set_baseline_replaces_previous(self):
        proc = FieldNormalization()
        proc.set_baseline(np.array([1.0, 0.0, 0.0]))
        proc.set_baseline(np.array([0.0, 0.0, 0.0]))
        raw = np.array([3.0, 4.0, 0.0])
        result = proc.apply(raw)
        np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-6)
