"""Tests for perception.threed.frame_stream.

The fixtures are written with np.save on object arrays, i.e. the exact layout
the extractor leaves behind for `dtype=object` keys — decoding it correctly is
the whole point of the module, so nothing here stubs out the file format.
"""

import numpy as np
import pytest

from perception.threed.frame_stream import (
    ArrayFrameReader,
    UnsupportedFrameLayout,
    open_frame_reader,
    peek_npy_header,
)


def _save_object_array(path, src):
    """Write `src` as an object-dtype .npy — per-pixel boxed scalars, as recorded."""
    boxed = np.empty(src.shape, dtype=object)
    boxed[...] = src
    np.save(path, boxed)
    return path


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# Covers each scalar opcode the decoder handles: BINFLOAT for float depth,
# BININT2 for raw uint16 depth, BININT1 for small values, and a mix of the last
# two — which is what a real depth frame is, flipping between them wherever the
# value crosses 255.
@pytest.mark.parametrize("kind", ["float", "uint16", "small_int", "mixed"])
def test_object_array_frames_round_trip(tmp_path, rng, kind):
    if kind == "float":
        src = rng.random((6, 12, 15))
    elif kind == "uint16":
        src = rng.integers(1000, 60000, (6, 12, 15))
    elif kind == "small_int":
        src = rng.integers(0, 200, (6, 12, 15))
    else:
        src = rng.integers(0, 200, (6, 12, 15))
        src[:, ::3] = rng.integers(1000, 60000, src[:, ::3].shape)

    path = _save_object_array(tmp_path / f"{kind}.npy", src)

    with open_frame_reader(path) as reader:
        assert reader.num_frames == 6
        assert reader.frame_shape == (12, 15)
        frames = dict(reader.iter_frames())
        assert sorted(frames) == list(range(6))
        for i, frame in frames.items():
            assert np.allclose(frame, src[i].astype(np.float32))


def test_needed_mask_decodes_only_requested_frames(tmp_path, rng):
    src = rng.random((8, 5, 7))
    path = _save_object_array(tmp_path / "needed.npy", src)

    needed = np.zeros(8, dtype=bool)
    needed[[1, 6]] = True
    with open_frame_reader(path) as reader:
        got = dict(reader.iter_frames(needed=needed))

    assert sorted(got) == [1, 6]
    assert np.allclose(got[6], src[6].astype(np.float32))


def test_frame_seeks_after_a_pass(tmp_path, rng):
    """frame() must land on the right frame both from remembered offsets and cold."""
    src = rng.random((8, 5, 7))
    path = _save_object_array(tmp_path / "seek.npy", src)

    with open_frame_reader(path) as reader:
        list(reader.iter_frames())                       # remembers every frame's offset
        assert np.allclose(reader.frame(3), src[3].astype(np.float32))
        assert np.allclose(reader.frame(7), src[7].astype(np.float32))

    with open_frame_reader(path) as reader:               # cold: walks forward from 0
        assert np.allclose(reader.frame(5), src[5].astype(np.float32))
        with pytest.raises(IndexError):
            reader.frame(8)


def test_none_elements_decode_as_nan(tmp_path, rng):
    boxed = np.empty((3, 4, 5), dtype=object)
    boxed[...] = rng.random((3, 4, 5))
    boxed[1, 2, 3] = None
    np.save(tmp_path / "none.npy", boxed)

    with open_frame_reader(tmp_path / "none.npy") as reader:
        frame = reader.frame(1)
    assert np.isnan(frame[2, 3])
    assert not np.isnan(frame[0, 0])


def test_plain_dtype_array_is_read_lazily(tmp_path, rng):
    """Plain-dtype files keep their native dtype and are backed by an mmap."""
    src = rng.integers(0, 60000, (5, 9, 11)).astype(np.uint16)
    np.save(tmp_path / "plain.npy", src)

    with open_frame_reader(tmp_path / "plain.npy") as reader:
        assert isinstance(reader, ArrayFrameReader)
        assert reader.dtype == np.uint16
        assert np.array_equal(np.stack([f for _, f in reader.iter_frames()]), src)
        assert np.array_equal(reader.frame(3), src[3])


def test_non_scalar_object_elements_are_rejected(tmp_path, rng):
    """An (N,) array of per-frame arrays can't be opcode-walked — say so, don't guess."""
    boxed = np.empty(4, dtype=object)
    for i in range(4):
        boxed[i] = rng.random((3, 3))
    np.save(tmp_path / "ragged.npy", boxed)

    with pytest.raises(UnsupportedFrameLayout):
        open_frame_reader(tmp_path / "ragged.npy")


def test_peek_npy_header_does_not_load_data(tmp_path, rng):
    src = rng.random((4, 6, 8))
    _save_object_array(tmp_path / "hdr.npy", src)
    shape, dtype = peek_npy_header(tmp_path / "hdr.npy")
    assert shape == (4, 6, 8)
    assert dtype == np.dtype("O")
