"""Stream RGB color from an Orbbec camera (1920x1080 @ 15 fps)."""
import sys
import cv2
import tty
import termios

from pyorbbecsdk import Config, OBError, OBSensorType, OBFormat, Pipeline, VideoStreamProfile

ESC_KEY = 27


def _get_color_frame(pipeline):
    frames = pipeline.wait_for_frames(100)
    if frames is None:
        return None
    frame = frames.get_color_frame()
    if frame is None:
        return None
    data = frame.get_data()
    image = data.reshape((1080, 1920, 3))
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _wait_key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    config = Config()
    pipeline = Pipeline()
    try:
        profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        try:
            profile: VideoStreamProfile = profiles.get_video_stream_profile(1920, 0, OBFormat.RGB, 15)
        except OBError as e:
            print(e)
            profile = profiles.get_default_video_stream_profile()
        config.enable_stream(profile)
    except Exception as e:
        print(e)
        return

    pipeline.start(config)
    print("Stream started. Press 's' to save, 'q' to quit.")
    try:
        while True:
            image = _get_color_frame(pipeline)
            if image is None:
                continue
            key = _wait_key()
            if key == "q":
                break
            elif key == "s":
                cv2.imwrite("color_image.png", image)
                print("Saved color_image.png")
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
