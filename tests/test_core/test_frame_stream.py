"""Tests for core.frame_stream.

The fixtures are written with np.save on object arrays, i.e. the exact layout
`save_recordings()` produces for `dtype=object` keys — decoding it correctly is
the whole point of the module, so nothing here stubs out the file format.
"""

import io

import numpy as np
import pytest

from core.frame_stream import (
    ArrayFrameReader,
    UnsupportedFrameLayout,
    open_frame_reader,
    open_pickled_frame_stream,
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


# ── open_pickled_frame_stream: the forward-only variant ───────────────────────


class _ForwardOnlyStream(io.RawIOBase):
    """A stream that reads and tells but refuses to seek.

    Stands in for zipfile.ZipExtFile's *behaviour* rather than its interface: it
    can technically seek, but only by re-inflating from the member's start, so
    the reader must not rely on it. Refusing outright turns a silent performance
    cliff into a test failure.
    """

    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, size=-1):
        return self._buf.read(size)

    def tell(self):
        return self._buf.tell()

    def seekable(self):
        return False

    def seek(self, *args):
        raise OSError("stream is not seekable")


def test_pickled_stream_decodes_without_seeking(tmp_path, rng):
    """The whole point: no seek, including the rewind past the pickle preamble."""
    src = rng.integers(0, 60000, (5, 9, 11))
    path = _save_object_array(tmp_path / "stream.npy", src)
    shape, dtype = peek_npy_header(path)
    assert dtype == np.dtype("O")

    with open_pickled_frame_stream(_ForwardOnlyStream(path.read_bytes()), shape) as reader:
        assert reader.num_frames == 5
        assert reader.frame_shape == (9, 11)
        frames = dict(reader.iter_frames())

    assert sorted(frames) == list(range(5))
    for i, frame in frames.items():
        assert np.array_equal(frame, src[i].astype(np.float32))


def test_pickled_stream_honours_out_dtype(tmp_path, rng):
    """Image keys decode straight to uint8 — the extractor writes them as PNGs."""
    src = rng.integers(0, 256, (3, 4, 6, 3), dtype=np.uint8)
    path = _save_object_array(tmp_path / "img.npy", src)
    shape, _ = peek_npy_header(path)

    with open_pickled_frame_stream(_ForwardOnlyStream(path.read_bytes()), shape,
                                   out_dtype=np.uint8) as reader:
        assert reader.dtype == np.uint8
        frames = dict(reader.iter_frames())

    for i, frame in frames.items():
        assert frame.dtype == np.uint8
        assert np.array_equal(frame, src[i])


def test_pickled_stream_is_single_pass(tmp_path, rng):
    src = rng.random((3, 4, 5))
    path = _save_object_array(tmp_path / "once.npy", src)
    shape, _ = peek_npy_header(path)

    with open_pickled_frame_stream(_ForwardOnlyStream(path.read_bytes()), shape) as reader:
        list(reader.iter_frames())
        with pytest.raises(RuntimeError):
            list(reader.iter_frames())


def test_pickled_stream_rejects_non_scalar_elements(tmp_path, rng):
    boxed = np.empty(4, dtype=object)
    for i in range(4):
        boxed[i] = rng.random((3, 3))
    np.save(tmp_path / "ragged.npy", boxed)
    data = (tmp_path / "ragged.npy").read_bytes()

    with pytest.raises(UnsupportedFrameLayout):
        open_pickled_frame_stream(_ForwardOnlyStream(data), (4,))
    with pytest.raises(UnsupportedFrameLayout):
        # A per-frame axis exists here, so the rejection has to come from the
        # element opcode itself rather than from the shape check.
        open_pickled_frame_stream(_ForwardOnlyStream(data), (2, 2))
