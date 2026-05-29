import cv2
import numpy as np
import os


def fix_segmentation_masks(npy_path):
    """
    Fix duplicate consecutive masks in a segmentation_masks.npy file.

    For each camera, if a mask is identical to the previous frame's mask and
    is not empty, replace it with an empty mask. The comparison always uses the
    original mask, not the (possibly zeroed) saved value.

    The original file is renamed with an _old suffix and the corrected data is
    saved in its place.

    Args:
        npy_path: Path to the .npy file containing a list of dicts with segmentation masks
    """
    data = np.load(npy_path, allow_pickle=True)

    corrected = []
    prev_masks = {}

    for idx, frame_data in enumerate(data):
        corrected_frame = {}
        for camera, mask in frame_data.items():
            if mask is None:
                corrected_frame[camera] = mask
                continue

            # Normalize to uint8
            mask_uint8 = mask.astype(np.uint8) * 255 if mask.max() <= 1 else mask.astype(np.uint8)

            prev = prev_masks.get(camera)
            # Always store the original so future comparisons are unaffected
            prev_masks[camera] = mask_uint8

            if prev is not None and np.array_equal(mask_uint8, prev) and mask_uint8.sum() != 0:
                print(f"Frame {idx} camera {camera}: identical non-empty mask -> replaced with empty")
                corrected_frame[camera] = np.zeros_like(mask_uint8)
            else:
                corrected_frame[camera] = mask_uint8

        corrected.append(corrected_frame)

    # Rename original file
    old_path = npy_path.replace(".npy", "_old.npy")
    os.rename(npy_path, old_path)
    print(f"Original saved as: {old_path}")

    np.save(npy_path, corrected)
    print(f"Corrected file saved as: {npy_path}")

    # save masks individually in segementation_masks_output
    output_dir = os.path.join(os.path.dirname(npy_path), "segmentation_masks_output")
    os.makedirs(output_dir, exist_ok=True)
    for idx, frame_data in enumerate(corrected):
        for camera, mask in frame_data.items():
            if mask is not None:
                output_path = os.path.join(output_dir, f"frame_{idx:06d}_{camera}_mask.png")
                # Save as binary image (0 and 255)
                mask_to_save = (mask > 0).astype(np.uint8) * 255
                cv2.imwrite(output_path, mask_to_save)
                print(f"Saved mask for frame {idx} camera {camera} to {output_path}")


if __name__ == "__main__":
    npy_file = "/mnt/dataset_drive/ayad/data/recordings/d2t_data/fruits/strawberries/strawberry_0/extracted_recording_1760631203/segmentation_masks/segmentation_masks.npy"

    fix_segmentation_masks(npy_file)
