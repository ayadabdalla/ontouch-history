import numpy as np
import pytest

from touch.preprocessing.optical.background import BackgroundSubtraction
from touch.preprocessing.optical.normalization import ChannelNormalization
from touch.preprocessing.optical.deformation import DeformationMap


class TestBackgroundSubtraction:
    def test_no_background_returns_input_unchanged(self, rgb_frame):
        proc = BackgroundSubtraction()
        result = proc.apply(rgb_frame)
        np.testing.assert_array_equal(result, rgb_frame)

    def test_identical_background_produces_midpoint(self, rgb_frame):
        proc = BackgroundSubtraction()
        proc.set_background(rgb_frame)
        result = proc.apply(rgb_frame)
        # diff = 0, clipped(0 + 128) = 128 everywhere
        np.testing.assert_array_equal(result, np.full_like(rgb_frame, 128))

    def test_output_clipped_to_uint8_range(self):
        bg = np.zeros((10, 10, 3), dtype=np.uint8)
        frame = np.full((10, 10, 3), 200, dtype=np.uint8)
        proc = BackgroundSubtraction()
        proc.set_background(bg)
        result = proc.apply(frame)
        assert result.dtype == np.uint8
        assert result.max() <= 255
        assert result.min() >= 0

    def test_output_dtype_is_uint8(self, rgb_frame):
        proc = BackgroundSubtraction()
        proc.set_background(rgb_frame)
        assert proc.apply(rgb_frame).dtype == np.uint8

    def test_set_background_accepts_float_input(self):
        bg = np.random.rand(10, 10, 3).astype(np.float32) * 255
        proc = BackgroundSubtraction()
        proc.set_background(bg)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        result = proc.apply(frame)
        assert result.dtype == np.uint8


class TestChannelNormalization:
    def test_uniform_channel_maps_to_zero(self):
        frame = np.full((10, 10, 3), 128, dtype=np.uint8)
        result = ChannelNormalization().apply(frame)
        np.testing.assert_array_equal(result, 0)

    def test_output_spans_full_range(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[0, 0, 0] = 255
        result = ChannelNormalization().apply(frame)
        assert result[..., 0].max() == 255
        assert result[..., 0].min() == 0

    def test_output_dtype_is_uint8(self, rgb_frame):
        assert ChannelNormalization().apply(rgb_frame).dtype == np.uint8

    def test_output_shape_preserved(self, rgb_frame):
        result = ChannelNormalization().apply(rgb_frame)
        assert result.shape == rgb_frame.shape

    def test_channels_normalized_independently(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[..., 0] = np.arange(16, dtype=np.uint8).reshape(4, 4)  # range 0–15
        frame[..., 1] = 50  # uniform
        frame[..., 2] = np.arange(16, dtype=np.uint8).reshape(4, 4) * 2  # range 0–30
        result = ChannelNormalization().apply(frame)
        # both non-uniform channels should max at 255
        assert result[..., 0].max() == 255
        assert result[..., 2].max() == 255
        # uniform channel maps to 0
        assert result[..., 1].max() == 0


class TestDeformationMap:
    def test_neutral_128_frame_produces_zeros(self):
        frame = np.full((10, 10, 3), 128, dtype=np.uint8)
        result = DeformationMap().apply(frame)
        np.testing.assert_allclose(result, 0.0, atol=1e-5)

    def test_3channel_input_produces_single_channel(self, rgb_frame):
        result = DeformationMap().apply(rgb_frame)
        assert result.ndim == 2
        assert result.shape == rgb_frame.shape[:2]

    def test_output_dtype_is_float32(self, rgb_frame):
        assert DeformationMap().apply(rgb_frame).dtype == np.float32

    def test_output_is_nonnegative(self, rgb_frame):
        result = DeformationMap().apply(rgb_frame)
        assert result.min() >= 0.0

    def test_grayscale_input(self, gray_frame):
        result = DeformationMap().apply(gray_frame)
        assert result.ndim == 2
        assert result.dtype == np.float32

    def test_known_deformation_value(self):
        # single pixel with channel values [128+3, 128+4, 128] → norm([3,4,0]) = 5
        frame = np.array([[[131, 132, 128]]], dtype=np.uint8)
        result = DeformationMap().apply(frame)
        assert result[0, 0] == pytest.approx(5.0, abs=1e-4)
