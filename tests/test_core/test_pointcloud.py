import numpy as np
import open3d as o3d
import pytest

from core.pointcloud import make_o3d_intrinsics, depth_color_mask_to_rgbd


class TestMakeO3DIntrinsics:
    def test_returns_pinhole_intrinsic(self):
        intr = make_o3d_intrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
        assert isinstance(intr, o3d.camera.PinholeCameraIntrinsic)

    def test_dimensions_stored_correctly(self):
        intr = make_o3d_intrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
        assert intr.width == 640
        assert intr.height == 480

    def test_focal_lengths_stored_correctly(self):
        intr = make_o3d_intrinsics(615.0, 618.0, 320.0, 240.0, 640, 480)
        fx, fy = intr.get_focal_length()
        assert fx == pytest.approx(615.0)
        assert fy == pytest.approx(618.0)

    def test_principal_point_stored_correctly(self):
        intr = make_o3d_intrinsics(600.0, 600.0, 321.5, 241.5, 640, 480)
        cx, cy = intr.get_principal_point()
        assert cx == pytest.approx(321.5)
        assert cy == pytest.approx(241.5)


class TestDepthColorMaskToRgbd:
    def test_none_mask_returns_none(self, rgb_frame, depth_frame):
        result = depth_color_mask_to_rgbd(rgb_frame, depth_frame, mask=None)
        assert result is None

    def test_valid_input_returns_rgbd_image(self, rgb_frame, depth_frame, binary_mask):
        result = depth_color_mask_to_rgbd(rgb_frame, depth_frame, binary_mask)
        assert isinstance(result, o3d.geometry.RGBDImage)

    def test_mismatched_color_depth_raises(self):
        color = np.zeros((240, 320, 3), dtype=np.uint8)
        depth = np.zeros((480, 640), dtype=np.float32)
        mask = np.ones((480, 640), dtype=np.uint8)
        with pytest.raises(ValueError, match="spatial dims"):
            depth_color_mask_to_rgbd(color, depth, mask)

    def test_mismatched_mask_raises(self, rgb_frame, depth_frame):
        bad_mask = np.ones((100, 100), dtype=np.uint8)
        with pytest.raises(ValueError, match="mask"):
            depth_color_mask_to_rgbd(rgb_frame, depth_frame, bad_mask)

    def test_wrong_color_channels_raises(self, depth_frame, binary_mask):
        gray = np.zeros((240, 320), dtype=np.uint8)
        with pytest.raises(ValueError):
            depth_color_mask_to_rgbd(gray, depth_frame, binary_mask)

    def test_empty_mask_returns_none(self, rgb_frame, depth_frame):
        empty_mask = np.zeros((240, 320), dtype=np.uint8)
        result = depth_color_mask_to_rgbd(rgb_frame, depth_frame, empty_mask)
        assert result is None
