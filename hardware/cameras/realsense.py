from typing import Optional, Tuple
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None  # type: ignore[assignment]

from hardware.cameras.base import CameraInterface, CameraIntrinsics


class RealSenseCamera(CameraInterface):

    def initialize_stream(self, serial_number=None, cfg=None, expose=False):
        ctx = rs.context()
        connected_devices = ctx.query_devices()
        if not connected_devices:
            raise RuntimeError("No RealSense devices found.")
        selected_device = None
        if serial_number:
            for dev in connected_devices:
                if dev.get_info(rs.camera_info.serial_number) == serial_number:
                    selected_device = dev
                    break
            if selected_device is None:
                raise ValueError(f"Device with serial number {serial_number} not found.")
        else:
            selected_device = connected_devices[0]
            serial_number = selected_device.get_info(rs.camera_info.serial_number)
        print(f"Using RealSense device with serial number: {serial_number}")
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial_number)
        config.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
        config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)
        sensors = selected_device.query_sensors()
        color_sensor = None
        for sensor in sensors:
            if sensor.is_color_sensor() and serial_number != "218622278131":
                color_sensor = sensor
                break
        if serial_number == "218622278131":
            color_sensor = sensors[0]
        if color_sensor is not None:
            try:
                if expose:
                    if color_sensor.supports(rs.option.enable_auto_exposure):
                        color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                    if color_sensor.supports(rs.option.exposure):
                        color_sensor.set_option(rs.option.exposure, 32000)
                    if color_sensor.supports(rs.option.gain):
                        color_sensor.set_option(rs.option.gain, 64)
                else:
                    if color_sensor.supports(rs.option.enable_auto_exposure):
                        color_sensor.set_option(rs.option.enable_auto_exposure, 1)
            except Exception as e:
                print(f"Failed to set exposure/gain: {e}")
        profile = self.pipeline.start(config)
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        print("Color Intrinsics:", color_stream.get_intrinsics())
        print("RealSense stream started")
        return self.pipeline

    def get_image_from_stream(self, frame_index: int = 0) -> Optional[np.ndarray]:
        if not self.pipeline:
            return None
        frames = None
        for _ in range(20):
            try:
                frames = self.pipeline.wait_for_frames(5000)
                break
            except RuntimeError as e:
                print(f"Error waiting for frames: {e}")
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        return np.asanyarray(color_frame.get_data())

    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        try:
            frames = self.pipeline.wait_for_frames()
            align = rs.align(rs.stream.color)
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                return None, None, None
            depth_scale = depth_frame.get_units()
            color_data = np.asanyarray(color_frame.get_data()).copy()
            color_data = color_data[:, :, [2, 1, 0]].copy()
            hole_filling = rs.hole_filling_filter()
            depth_data = np.asanyarray(hole_filling.process(depth_frame).get_data()).copy()
            return color_data, depth_data, depth_scale
        except RuntimeError as e:
            print(f"RealSense frame capture failed: {e}")
            return None, None, None

    def get_intrinsics(self) -> CameraIntrinsics:
        if not self.pipeline:
            return None
        profile = self.pipeline.get_active_profile()
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        return CameraIntrinsics(
            fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy,
            k1=intr.coeffs[0], k2=intr.coeffs[1],
            p1=intr.coeffs[2], p2=intr.coeffs[3], k3=intr.coeffs[4],
        )

    def stop_stream(self):
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense stream stopped")
