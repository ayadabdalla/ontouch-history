# main.py
# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************

import argparse
import sys
import cv2

# import the camera wrapper
from hardware.cameras.orbbec import OrbbecCamera

ESC_KEY = 27


def main(argv):
    """
    Entry point for the Orbbec RGB-D camera streaming application.

    This function initializes the Orbbec camera stream, optionally enabling 
    hardware frame synchronization, and processes RGB-D frames in real-time 
    for visualization.

    Args:
        argv (list): Command-line arguments passed to the script.

    Command-line Arguments:
        -s, --enable_sync (bool, default=True): Enable hardware frame synchronization.

    Raises:
        RuntimeError: If the camera stream fails to initialize after 100 attempts.

    Behavior:
        - Initializes the Orbbec camera stream with the specified synchronization flag.
        - Continuously retrieves aligned RGB-D frames and visualizes them.
        - Logs the depth scale for each frame.
        - Handles graceful termination on `ESC` key press or `KeyboardInterrupt`.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-s", "--enable_sync",
        help="Enable hardware frame synchronization (default: True)",
        type=bool,
        default=True
    )
    args = parser.parse_args(argv)

    # initialize and start the Orbbec stream (respecting sync flag)
    camera = OrbbecCamera()
    pipeline = None
    for _ in range(1000):
        try:
            pipeline = camera.initialize_stream(enable_sync=args.enable_sync)
            if pipeline:
                break
        except Exception as e:
            print(f"Retrying due to error: {e}")
    if not pipeline:
        raise RuntimeError("Failed to initialize stream after 1000 attempts")

    try:
        while True:
            # get aligned and filtered frames
            color, depth, depth_scale = camera.get_aligned_rgbd(timeout_ms=1000)
            if color is None or depth is None:
                continue
            # log the depth scale
            print(f"Depth scale: {1/depth_scale} m/step")
            # visualize color and depth
            cv2.imshow("color", color)
            depth_vis = cv2.normalize(
                depth, None, 0, 255,
                cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
            cv2.imshow("depth", depth_vis)

            if (cv2.waitKey(1) & 0xFF) == ESC_KEY:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if pipeline:
            pipeline.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
