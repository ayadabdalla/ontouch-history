#!/usr/bin/env python3

import argparse
import time

import cv2
import numpy as np

from touch.real.digit import DigitSensor


def add_label(image: np.ndarray, text: str) -> None:
    """Add a readable label with a black outline."""

    # Black outline
    cv2.putText(
        image,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )

    # White text
    cv2.putText(
        image,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize DIGIT background subtraction"
    )

    parser.add_argument(
        "--serial",
        required=True,
        help="DIGIT sensor serial number, for example D20955",
    )

    parser.add_argument(
        "--amplification",
        type=float,
        default=5.0,
        help="Amplification applied to the background-subtracted image",
    )

    args = parser.parse_args()

    sensor = DigitSensor(serial=args.serial)
    sensor.connect()

    try:
        print("Waiting for the sensor to stabilize.")
        print("Do not touch the sensor.")

        # Discard initial unstable frames.
        for _ in range(20):
            frame = sensor.get_frame()

            if frame is not None:
                time.sleep(0.05)

        # Capture one initial reference frame.
        background = sensor.get_frame()

        if background is None:
            raise RuntimeError("Could not capture the initial DIGIT frame.")

        background = background.copy()

        print("Initial background frame captured.")
        print("Press 'r' to recapture the background.")
        print("Press 'q' to quit.")

        while True:
            current = sensor.get_frame()

            if current is None:
                continue

            # Ensure the current frame has the same size as the background.
            if current.shape != background.shape:
                current = cv2.resize(
                    current,
                    (background.shape[1], background.shape[0]),
                )

            # Subtract the initial frame from the current frame.
            # absdiff avoids negative pixel values.
           # Absolute difference between current and initial frame
            background_subtracted = cv2.absdiff(
                current,
                background,
            )

            # Convert the RGB difference image to grayscale
            background_subtracted_gray = cv2.cvtColor(
                background_subtracted,
                cv2.COLOR_RGB2GRAY,
            )

            # Amplify small differences
            background_subtracted_gray = np.clip(
                background_subtracted_gray.astype(np.float32)
                * args.amplification,
                0,
                255,
            ).astype(np.uint8)

            # Convert grayscale to BGR only so np.hstack can combine all images
            background_subtracted_gray_bgr = cv2.cvtColor(
                background_subtracted_gray,
                cv2.COLOR_GRAY2BGR,
            )

            # Heatmap version of the same grayscale difference
            background_subtracted_heatmap = cv2.applyColorMap(
                background_subtracted_gray,
                cv2.COLORMAP_TURBO,
            )

            # Convert DIGIT RGB images to BGR for OpenCV
            background_bgr = cv2.cvtColor(
                background,
                cv2.COLOR_RGB2BGR,
            )

            current_bgr = cv2.cvtColor(
                current,
                cv2.COLOR_RGB2BGR,
            )

            # Labels
            add_label(
                background_bgr,
                "Initial Frame",
            )

            add_label(
                current_bgr,
                "Current Frame",
            )

            add_label(
                background_subtracted_gray_bgr,
                "Background Subtracted Grayscale",
            )

            add_label(
                background_subtracted_heatmap,
                "Background Subtracted Heatmap",
            )

            # Display four panels
            display = np.hstack(
                [
                    background_bgr,
                    current_bgr,
                    background_subtracted_gray_bgr,
                    background_subtracted_heatmap,
                ]
            )

            cv2.imshow(
                "DIGIT Background Subtraction",
                display,
            )
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                background = current.copy()
                print("Background frame recaptured.")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        sensor.disconnect()
        cv2.destroyAllWindows()
        print("Sensor disconnected.")


if __name__ == "__main__":
    main()