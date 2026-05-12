"""
Merge per-frame SAM3D .npy files into a single dense array.

Input:  directory of frame_XXXXXX.npy files  OR  an already-merged .npy file (re-validates)
Output: sam3D_all_frames.npy — list of length (max_frame + 1),
        each entry is {cam: data_dict} or {cam: None} for missing frames.

Usage:
    python sam3d_merge_outputs.py <input_path> <cam>
"""
import os
import sys

import numpy as np

if len(sys.argv) < 3:
    print("Usage: sam3d_merge_outputs.py <input_path> <cam>")
    sys.exit(1)

INPUT_PATH = sys.argv[1]
cam = sys.argv[2]
OUT_PATH = os.path.join(os.path.dirname(INPUT_PATH), "sam3D_all_frames.npy")

if os.path.isfile(INPUT_PATH) and INPUT_PATH.endswith(".npy"):
    print("[INFO] Re-validating already-merged file")
    data = np.load(INPUT_PATH, allow_pickle=True)
    all_frames = [entry if (isinstance(entry, dict) and cam in entry) else {cam: None}
                  for entry in data]

elif os.path.isdir(INPUT_PATH):
    print("[INFO] Merging per-frame directory")
    frame_files = sorted(f for f in os.listdir(INPUT_PATH) if f.endswith(".npy"))
    if not frame_files:
        raise RuntimeError("No .npy files found")

    indices = []
    for f in frame_files:
        try:
            indices.append(int(f.replace("frame_", "").replace(".npy", "")))
        except ValueError:
            pass
    if not indices:
        raise RuntimeError("No valid frame indices found")

    all_frames = [{cam: None}] * (max(indices) + 1)
    for f in frame_files:
        try:
            idx = int(f.replace("frame_", "").replace(".npy", ""))
            entry = np.load(os.path.join(INPUT_PATH, f), allow_pickle=True).item()
            if isinstance(entry, dict) and cam in entry:
                all_frames[idx] = entry
                print(f"[ok] frame {idx}")
            else:
                print(f"[warn] frame {idx} invalid format")
        except Exception as exc:
            print(f"[err] {f}: {exc}")
else:
    raise RuntimeError(f"Unsupported input: {INPUT_PATH}")

np.save(OUT_PATH, all_frames)
valid = sum(f[cam] is not None for f in all_frames)
print(f"\nDone. total={len(all_frames)}  valid={valid}")
print(f"Saved: {OUT_PATH}")
