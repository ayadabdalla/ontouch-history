"""Tests for the streaming export paths in extract_interactive_controller_data.

The fixtures are real `.npz` files written the way `save_recordings()` writes
them — per-frame keys boxed as `dtype=object`, which numpy broadcasts down to
per-pixel objects. Unpickling one of those whole is the OOM this module exists
to avoid, so nothing here stubs out the container format.
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "collection" / "scripts" / "extract_interactive_controller_data.py")


@pytest.fixture(scope="module")
def extract():
    """Load the script by path — collection/scripts/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("extract_interactive_controller_data", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _boxed(src: np.ndarray) -> np.ndarray:
    """Re-box an array the way np.array(frames, dtype=object) does: per element."""
    out = np.empty(src.shape, dtype=object)
    out[...] = src
    return out


def _run(extract, tmp_path: Path, payload: dict) -> Path:
    recording = tmp_path / "run1"
    recording.mkdir()
    np.savez_compressed(recording / "rec.npz", **payload)

    processor = extract.DataCollectionProcessor(str(tmp_path), "run1/rec.npz", display=False)
    try:
        processor.process()
        processor.export_data()
    finally:
        processor.close()
    return recording / "extracted_rec"


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_object_depth_key_exports_as_a_plain_mmapable_array(extract, tmp_path, rng):
    """The regression that matters: object in, plain float32 out, never unpickled whole.

    np.load(mmap_mode="r") is the assertion with teeth — it *only* works on a plain
    dtype, so it fails outright if the object array was passed through as before.
    """
    depth = rng.integers(200, 60000, (6, 12, 15)).astype(np.uint16)
    out = _run(extract, tmp_path, {"orbbec_depth_data": _boxed(depth)})

    written = np.load(out / "orbbec_depth_data" / "orbbec_depth_data.npy", mmap_mode="r")
    assert written.dtype == np.float32
    assert np.array_equal(np.asarray(written), depth.astype(np.float32))


def test_object_color_key_exports_as_pngs(extract, tmp_path, rng):
    color = rng.integers(0, 256, (4, 9, 11, 3), dtype=np.uint8)
    out = _run(extract, tmp_path, {"orbbec_color_images": _boxed(color)})

    pngs = sorted((out / "orbbec_color_images").glob("*.png"))
    assert [p.name for p in pngs] == [f"{i:05d}.png" for i in range(4)]
    for i, png in enumerate(pngs):
        # Orbbec frames are already BGR, so cv2 round-trips them untouched.
        assert np.array_equal(cv2.imread(str(png), cv2.IMREAD_UNCHANGED), color[i])


def test_object_realsense_color_is_converted_to_bgr(extract, tmp_path, rng):
    """RealSense hands back RGB; the streamed path must still flip it like the loaded one."""
    color = rng.integers(0, 256, (3, 5, 7, 3), dtype=np.uint8)
    out = _run(extract, tmp_path, {"rsD405_color_images": _boxed(color)})

    for i, png in enumerate(sorted((out / "rsD405_color_images").glob("*.png"))):
        assert np.array_equal(cv2.imread(str(png), cv2.IMREAD_UNCHANGED), color[i][..., ::-1])


def test_plain_and_low_rank_keys_still_export(extract, tmp_path, rng):
    """The pre-existing paths are untouched by the object-dtype dispatch."""
    depth = rng.integers(200, 60000, (5, 8, 9)).astype(np.uint16)
    poses = rng.random((5, 4, 4))
    widths = rng.random(5)
    out = _run(extract, tmp_path, {
        "rsD435_depth_data": depth,          # plain, streamed
        "robot_poses": poses,                # plain, streamed, numeric-keyword key
        "gripper_widths": widths,            # low-rank, full load
    })

    assert np.array_equal(
        np.load(out / "rsD435_depth_data" / "rsD435_depth_data.npy", mmap_mode="r"), depth)
    assert np.allclose(np.load(out / "robot_poses" / "robot_poses.npy"), poses)
    assert np.allclose(np.load(out / "gripper_widths" / "gripper_widths.npy"), widths)


def test_non_scalar_object_elements_fall_back_to_a_full_load(extract, tmp_path, caplog):
    """An object key the opcode walker can't read must still export, not crash."""
    boxed = np.empty((2, 3, 4), dtype=object)
    for idx in np.ndindex(boxed.shape):
        boxed[idx] = {"v": int(idx[0])}

    out = _run(extract, tmp_path, {"weird_object_data": boxed})

    assert "not streamable" in caplog.text
    written = np.load(out / "weird_object_data" / "weird_object_data.npy", allow_pickle=True)
    assert written[1, 2, 3] == {"v": 1}
