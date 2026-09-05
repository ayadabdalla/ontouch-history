import numpy as np
import pytest

from touch.preprocessing.optical.background import BackgroundSubtraction
from touch.preprocessing.optical.contact_contrast import ContactContrast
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


class TestContactContrast:
    def test_uint8_output_single_channel(self, rgb_frame):
        proc = ContactContrast(background=rgb_frame)
        result = proc.apply(rgb_frame)
        assert result.ndim == 2
        assert result.dtype == np.uint8
        assert result.shape == rgb_frame.shape[:2]

    def test_background_of_differing_size_is_resized(self, rgb_frame):
        import cv2
        small = cv2.resize(rgb_frame, (rgb_frame.shape[1] // 2, rgb_frame.shape[0] // 2))
        result = ContactContrast(background=small).apply(rgb_frame)
        assert result.shape == rgb_frame.shape[:2]

    def test_diff_is_signed(self, rgb_frame):
        """Indent and release must land on opposite sides of mid-grey, unlike absdiff."""
        bg = np.full_like(rgb_frame, 128)
        brighter = np.full_like(rgb_frame, 160)
        darker = np.full_like(rgb_frame, 96)
        proc = ContactContrast(background=bg, clahe_clip=0.0, gamma=1.0, normalize=False)
        assert proc.signed_luma(brighter).mean() > 0
        assert proc.signed_luma(darker).mean() < 0
        assert proc.apply(brighter).mean() > 127
        assert proc.apply(darker).mean() < 127

    def test_float01_and_uint8_inputs_agree(self, rgb_frame):
        bg = np.roll(rgb_frame, 1, axis=0)
        u8 = ContactContrast(background=bg).apply(rgb_frame)
        f32 = ContactContrast(background=bg.astype(np.float32) / 255.0).apply(
            rgb_frame.astype(np.float32) / 255.0
        )
        assert np.abs(u8.astype(int) - f32.astype(int)).max() <= 1

    def test_matches_dataset_viewer_pipeline(self):
        """Bit-exact against the inline filter this class was extracted from."""
        import cv2
        rng = np.random.default_rng(0)
        frame = rng.random((32, 48, 3), dtype=np.float32)
        bg = rng.random((32, 48, 3), dtype=np.float32)

        gray = (frame - bg) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        expected = (np.clip(gray * 0.5 + 0.5, 0, 1) * 255).round().astype(np.uint8)
        expected = cv2.createCLAHE(clipLimit=24.0, tileGridSize=(4, 4)).apply(expected)
        expected = cv2.normalize(expected, None, 0, 255, cv2.NORM_MINMAX)
        lut = (np.power(np.arange(256) / 255.0, 0.5) * 255).astype(np.uint8)
        expected = lut[expected]

        assert np.array_equal(ContactContrast().apply(frame, background=bg), expected)

    def test_no_background_returns_stretched_frame(self, rgb_frame):
        result = ContactContrast().apply(rgb_frame)
        assert result.shape == rgb_frame.shape[:2]
        assert result.dtype == np.uint8

    def test_colormap_output_is_bgr(self, rgb_frame):
        result = ContactContrast(background=rgb_frame).apply_colormap(rgb_frame)
        assert result.shape == (*rgb_frame.shape[:2], 3)
        assert result.dtype == np.uint8
