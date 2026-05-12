"""
Extract segmentation mask images from a segmentation_masks.npy file.

Input Data Structure
--------------------
A .npy file saved with ``allow_pickle=True`` that contains a 1-D array of
dicts, one dict per timestep:

    data[t] = {
        "<camera_name>": np.ndarray | None,
        ...
    }

where ``<camera_name>`` is a string identifier (e.g. ``"cam_0"``, ``"top"``).

Each mask array is a 2-D binary image whose values are either:
  - boolean / uint8 in {0, 1}  (background / foreground), or
  - uint8 in {0, 255}          (already scaled to full byte range).

A ``None`` value indicates that no segmentation was available for that camera
at that timestep and the frame is skipped.

Typical directory layout that contains the file::

    <recording_dir>/
    └── segmentation_masks/
        └── segmentation_masks.npy

Expected Output
---------------
One PNG image per (timestep, camera) pair is written to::

    <same directory as the .npy file>/segmentation_masks_output/
        frame_000000_<camera>_mask.png
        frame_000001_<camera>_mask.png
        ...

Each PNG is an 8-bit greyscale binary image with pixel values 0 (background)
or 255 (foreground).  The filename encodes the frame index (zero-padded to 6
digits) and the camera name.
"""

import cv2
import numpy as np
import os


def extract_segmentation_mask_images(npy_path):
    data = np.load(npy_path, allow_pickle=True)
    if data.ndim == 0:
        data = data.item()

    output_dir = os.path.join(os.path.dirname(npy_path), "segmentation_masks_output")
    os.makedirs(output_dir, exist_ok=True)

    for camera in data:
        for idx, mask in enumerate(data[camera]):
            if mask is None:
                continue

            mask_uint8 = mask.astype(np.uint8) * 255 if mask.max() <= 1 else mask.astype(np.uint8)
            mask_binary = (mask_uint8 > 0).astype(np.uint8) * 255

            output_path = os.path.join(output_dir, f"frame_{idx:06d}_{camera}_mask.png")
            cv2.imwrite(output_path, mask_binary)
            print(f"Saved mask for frame {idx} camera {camera} to {output_path}")


if __name__ == "__main__":
    npy_file = "/mnt/dataset_drive/ayad/data/recordings/d2t_data/fruits/strawberries/strawberry_0/extracted_recording_1760631203/segmentation_masks/segmentation_masks.npy"

    extract_segmentation_mask_images(npy_file)
