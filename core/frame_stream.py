"""
frame_stream.py

Frame-at-a-time readers for per-frame `.npy` arrays — both the extracted ones
`collection/scripts/extract_interactive_controller_data.py` writes and the
still-compressed `.npz` members it reads — so neither side ever holds a whole
recording in RAM.

Two layouts show up:

* **plain dtype** — e.g. `(N, H, W) uint16`. Frames are fixed-width and can be
  sliced by byte offset; read via `mmap`, so any frame is O(1).

* **object dtype** — `save_recordings()` boxes some keys as `dtype=object` to
  tolerate the odd `None` frame, and `np.array(frames, dtype=object)` then
  broadcasts all the way down to *per-pixel* Python objects, so
  `orbbec_depth_data` is a 15 GB pickle of ~1.7e9 individual Python floats.
  `np.load(allow_pickle=True)` on that materializes every one of them — tens of
  GB of PyObjects — which is what has been killing these scripts. The readers
  below walk the pickle's opcode stream instead and decode it a frame at a
  time, so peak memory is one frame.

Two entry points, differing only in whether the source can seek:

* `open_frame_reader(path)` — a file on disk. One sequential pass, then a cheap
  re-read of the chosen frame (offsets seen during the pass are remembered, so
  `frame()` seeks straight there)::

      with open_frame_reader(depth_path) as reader:
          for idx, depth in reader.iter_frames(needed=eligible_mask):
              ...
          best = reader.frame(best_idx)

* `open_pickled_frame_stream(stream, shape)` — an already-open, forward-only
  byte stream, notably a `.npz` member mid-decompression. Single pass, no
  `frame()`; used by the extractor to transcode an object-dtype key without
  decompressing it whole.
"""

from __future__ import annotations

from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import numpy.lib.format as npy_format


class UnsupportedFrameLayout(RuntimeError):
    """Raised when a .npy can't be read frame-by-frame and must be loaded whole."""


def peek_npy_header(path) -> Tuple[Tuple[int, ...], np.dtype]:
    """Read only a .npy file's shape/dtype header, without touching its data."""
    with open(path, "rb") as f:
        version = npy_format.read_magic(f)
        if version == (1, 0):
            shape, _, dtype = npy_format.read_array_header_1_0(f)
        else:
            shape, _, dtype = npy_format.read_array_header_2_0(f)
    return tuple(shape), dtype


# --- pickle opcodes appearing in an object array of per-pixel scalars ---------
#
# np.save writes an object array as one pickle: an ndarray _reconstruct call
# whose state tuple ends in a flat list of every element in C order. The
# elements are plain Python scalars, so only a handful of opcodes ever appear,
# each self-delimiting and fixed-width. opcode -> (bytes incl. opcode, payload
# dtype); a None payload dtype means the opcode carries no value (NONE -> NaN).
_SCALAR_OPS: Dict[int, Tuple[int, Optional[np.dtype]]] = {
    0x47: (9, np.dtype(">f8")),   # G  BINFLOAT
    0x4B: (2, np.dtype("u1")),    # K  BININT1
    0x4D: (3, np.dtype("<u2")),   # M  BININT2
    0x4A: (5, np.dtype("<i4")),   # J  BININT
    0x4E: (1, None),              # N  NONE  (missing pixel/frame -> NaN)
}

# Bookkeeping opcodes interleaved with the elements: pickle appends the list in
# batches of 1000 (MARK ... APPENDS) and protocol 4 commits a FRAME roughly
# every 64 KB. Neither carries data — skip past them and keep reading elements.
_STRUCTURAL_OPS: Dict[int, int] = {
    0x28: 1,   # (       MARK
    0x65: 1,   # e       APPENDS
    0x5D: 1,   # ]       EMPTY_LIST
    0x94: 1,   # \x94    MEMOIZE
    0x95: 9,   # \x95    FRAME + 8-byte length
}

_MAX_OP_SIZE = max(max(s for s, _ in _SCALAR_OPS.values()), max(_STRUCTURAL_OPS.values()))

# How many element slots one vectorized run-detection pass looks at. The window
# gallops: it grows while runs keep filling it and shrinks when they don't, so
# the work per run stays proportional to the run rather than to the frame. It
# matters — a float frame is one run millions long, while an int depth frame
# alternates between BININT1 and BININT2 every few hundred pixels (whenever the
# value crosses 255), and scanning a whole frame's slots to find each of those
# short runs costs ~15x more than the decode itself.
_MIN_RUN_WINDOW = 1024
_MAX_RUN_WINDOW = 1 << 22

# The ndarray state tuple is (version, shape, dtype, is_fortran, data), so the
# element list always opens right after the is_fortran bool: NEWFALSE/NEWTRUE,
# EMPTY_LIST, MEMOIZE, MARK. Anchoring on that is far simpler than a general
# preamble walker, and the first opcode after it is validated below.
_LIST_ANCHORS = (b"\x89]\x94(", b"\x88]\x94(")
_PREAMBLE_SEARCH_BYTES = 4096


def _is_needed(needed, idx: int) -> bool:
    """Whether frame `idx` should be decoded. A `needed` mask shorter than the
    file (callers size it from the mask count, which can lag the depth count on
    an interrupted recording) means those trailing frames aren't wanted."""
    if needed is None:
        return True
    return idx < len(needed) and bool(needed[idx])


class ArrayFrameReader:
    """Frame reader over an already-indexable (N, ...) array.

    Used for plain-dtype files (backed by an mmap, so nothing is resident until
    a frame is touched) and as the wrapper a caller can fall back to when a file
    has to be loaded whole.
    """

    def __init__(self, arr):
        self._arr = arr
        self.num_frames = int(len(arr))
        self.frame_shape = tuple(arr.shape[1:])
        self.dtype = arr.dtype

    def iter_frames(self, needed=None) -> Iterator[Tuple[int, np.ndarray]]:
        for i in range(self.num_frames):
            if not _is_needed(needed, i):
                continue
            yield i, np.asarray(self._arr[i])

    def frame(self, idx: int) -> np.ndarray:
        return np.asarray(self._arr[idx])

    def close(self) -> None:
        self._arr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _PickledScalarStreamReader:
    """Forward-only frame reader for an object-dtype (N, ...) array of per-element scalars.

    Decodes the pickle's element stream directly rather than unpickling it, so
    only one frame is resident at a time. Runs of one opcode are decoded
    vectorized (the stream is homogeneous over long stretches — a whole float
    frame, or a spatial run of same-magnitude ints), which keeps this within
    a few seconds per GB rather than the per-element Python loop a generic
    unpickler would run.

    The source is read strictly forward and never seeked, so it works over a
    `zipfile.ZipExtFile` — an `.npz` member being decompressed, where seeking
    backwards means inflating from the top again — as well as a plain file. The
    price is that `iter_frames()` runs once and there is no `frame()`; the
    seekable subclass below adds both.
    """

    _CHUNK = 1 << 25  # 32 MiB reads; also bounds how many elements one vectorized run covers

    def __init__(self, stream, shape: Tuple[int, ...], out_dtype=np.float32, name: str = "<stream>"):
        self.num_frames = int(shape[0])
        self.frame_shape = tuple(shape[1:])
        self.dtype = np.dtype(out_dtype)
        self._frame_items = int(np.prod(self.frame_shape)) if self.frame_shape else 1
        self._path = name
        self._window = _MIN_RUN_WINDOW
        self._f = stream
        self._started = False
        self._data_start = self._find_data_start()

    # --- setup ---------------------------------------------------------------

    def _find_data_start(self) -> int:
        """Byte offset of the first element opcode, i.e. just past the pickle preamble.

        Leaves the cursor primed *at* that offset with the preamble bytes already
        read still buffered, rather than seeking back to it — that is what keeps
        this usable on a forward-only stream. Assumes the stream is at byte 0.
        """
        version = npy_format.read_magic(self._f)
        if version == (1, 0):
            npy_format.read_array_header_1_0(self._f)
        else:
            npy_format.read_array_header_2_0(self._f)
        pickle_start = self._f.tell()
        head = self._f.read(_PREAMBLE_SEARCH_BYTES)

        for anchor in _LIST_ANCHORS:
            idx = head.find(anchor)
            if idx != -1:
                start = pickle_start + idx + len(anchor)
                body = head[idx + len(anchor):]
                if body and body[0] not in _SCALAR_OPS and body[0] not in _STRUCTURAL_OPS:
                    # Elements are not plain scalars (e.g. an array of per-frame
                    # dicts or ndarrays) — those need a real unpickler.
                    raise UnsupportedFrameLayout(
                        f"{self._path}: object array elements are not scalars "
                        f"(first opcode 0x{body[0]:02x})"
                    )
                self._prime(start, body)
                return start
        raise UnsupportedFrameLayout(f"{self._path}: could not locate the pickled element list")

    # --- buffered opcode stream ---------------------------------------------

    def _prime(self, offset: int, buf: bytes = b"") -> None:
        """Point the cursor at `offset`, treating `buf` as the bytes already read there."""
        self._buf = buf
        self._view = np.frombuffer(buf, dtype=np.uint8)
        self._buf_start = offset
        self._pos = 0
        self._eof = False

    def _tell(self) -> int:
        return self._buf_start + self._pos

    def _ensure(self, need: int) -> int:
        """Make at least `need` bytes available from the cursor (fewer only at EOF)."""
        remaining = len(self._buf) - self._pos
        if remaining >= need or self._eof:
            return remaining
        tail = self._buf[self._pos:]
        chunk = self._f.read(self._CHUNK)
        if not chunk:
            self._eof = True
        self._buf_start += self._pos
        self._buf = tail + chunk
        self._view = np.frombuffer(self._buf, dtype=np.uint8)
        self._pos = 0
        return len(self._buf)

    def _consume(self, count: int, out: Optional[np.ndarray]) -> None:
        """Consume `count` elements, writing them to `out` (or discarding if None)."""
        filled = 0
        while filled < count:
            avail = self._ensure(_MAX_OP_SIZE)
            if avail <= 0:
                raise ValueError(f"{self._path}: pickle stream ended after {filled}/{count} elements")
            op = int(self._view[self._pos])

            spec = _SCALAR_OPS.get(op)
            if spec is None:
                skip = _STRUCTURAL_OPS.get(op)
                if skip is None:
                    raise ValueError(
                        f"{self._path}: unexpected pickle opcode 0x{op:02x} at byte {self._tell()}"
                    )
                self._pos += skip
                continue

            size, payload_dtype = spec
            if avail < size:
                raise ValueError(f"{self._path}: truncated element at byte {self._tell()}")

            # Take the longest run of this same opcode within the current window:
            # slot positions only line up on `size` boundaries while every element
            # in the run is this opcode, and comparing the leading byte of each
            # slot verifies exactly that — a mismatch ends the run. A run longer
            # than the window just continues on the next pass, with the window
            # doubled, so long runs cost O(run) and short ones don't pay for them.
            n = min(avail // size, count - filled, self._window)
            block = self._view[self._pos:self._pos + n * size].reshape(n, size)
            same = block[:, 0] == op
            if bool(same.all()):
                if n >= self._window:
                    self._window = min(self._window * 2, _MAX_RUN_WINDOW)
            else:
                n = int(np.argmax(~same))
                block = block[:n]
                self._window = max(_MIN_RUN_WINDOW, min(self._window, 2 * n))

            if out is not None:
                if payload_dtype is None:
                    out[filled:filled + n] = np.nan
                else:
                    out[filled:filled + n] = np.frombuffer(
                        block[:, 1:].tobytes(), dtype=payload_dtype
                    )
            filled += n
            self._pos += n * size

    def _read_frame(self, decode: bool) -> Optional[np.ndarray]:
        out = np.empty(self._frame_items, dtype=self.dtype) if decode else None
        self._consume(self._frame_items, out)
        return out.reshape(self.frame_shape) if decode else None

    # --- public API ----------------------------------------------------------

    def iter_frames(self, needed=None) -> Iterator[Tuple[int, np.ndarray]]:
        """Walk frames in order, decoding only those `needed` marks (all if None).

        Skipped frames still cost a pass over their bytes — the element stream has
        no index — but nothing is decoded or allocated for them. Single-pass: the
        source is forward-only, so there is no rewinding for a second call.
        """
        if self._started:
            raise RuntimeError(f"{self._path}: forward-only stream, iter_frames() runs once")
        self._started = True
        for i in range(self.num_frames):
            want = _is_needed(needed, i)
            frame = self._read_frame(want)
            if want:
                yield i, frame

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _PickledScalarFrameReader(_PickledScalarStreamReader):
    """Seekable variant, for an object-dtype `.npy` sitting on disk.

    Remembers each frame's byte offset as it walks, so `frame()` and repeated
    passes resume from the nearest one already seen instead of re-walking.
    """

    def __init__(self, path, shape: Tuple[int, ...], out_dtype=np.float32):
        super().__init__(open(path, "rb"), shape, out_dtype=out_dtype, name=str(path))
        # frame index -> file offset of its first element. Populated as frames are
        # walked, so a later frame() call seeks instead of re-walking from zero.
        self._offsets: Dict[int, int] = {0: self._data_start}

    def _goto(self, offset: int) -> None:
        self._f.seek(offset)
        self._prime(offset)

    def iter_frames(self, needed=None) -> Iterator[Tuple[int, np.ndarray]]:
        """Walk frames in order, decoding only those `needed` marks (all if None).

        Skipped frames still cost a pass over their bytes — the element stream has
        no index — but nothing is decoded or allocated for them.
        """
        self._goto(self._data_start)
        for i in range(self.num_frames):
            self._offsets[i] = self._tell()
            want = _is_needed(needed, i)
            frame = self._read_frame(want)
            if want:
                yield i, frame

    def frame(self, idx: int) -> np.ndarray:
        """Decode a single frame, resuming from the nearest offset already seen."""
        if not 0 <= idx < self.num_frames:
            raise IndexError(f"frame {idx} out of range (0..{self.num_frames - 1})")
        start = max(k for k in self._offsets if k <= idx)
        self._goto(self._offsets[start])
        for i in range(start, idx):
            self._offsets[i] = self._tell()
            self._read_frame(False)
        self._offsets[idx] = self._tell()
        return self._read_frame(True)


def open_frame_reader(path, out_dtype=np.float32):
    """Open a per-frame `.npy` for frame-at-a-time reading.

    Returns a reader exposing `num_frames`, `frame_shape`, `iter_frames(needed)`
    and `frame(idx)`. Plain-dtype arrays are mmap'd and returned in their native
    dtype; object-dtype arrays of scalars are decoded to `out_dtype`.

    Raises UnsupportedFrameLayout if the file can't be read this way (the caller
    should fall back to np.load).
    """
    shape, dtype = peek_npy_header(path)
    if len(shape) < 2:
        raise UnsupportedFrameLayout(f"{path}: shape {shape} has no per-frame axis")
    if dtype != np.dtype("O"):
        return ArrayFrameReader(np.load(path, mmap_mode="r"))
    return _PickledScalarFrameReader(path, shape, out_dtype=out_dtype)


def open_pickled_frame_stream(stream, shape: Tuple[int, ...], out_dtype=np.float32,
                              name: str = "<stream>"):
    """Frame-at-a-time reader over an already-open, forward-only object-dtype `.npy`.

    For callers holding a stream rather than a path — notably the extractor
    reading a `.npz` member, where the payload is one deflate stream and seeking
    backwards costs a full re-inflate. `stream` must be positioned at byte 0
    (the reader parses the `.npy` header itself); `shape` is that header's, read
    ahead of time from a separate handle. Exposes `num_frames`, `frame_shape`,
    `dtype` and a single-pass `iter_frames(needed)` — no `frame(idx)`.

    Raises UnsupportedFrameLayout if the elements aren't plain scalars.
    """
    if len(shape) < 2:
        raise UnsupportedFrameLayout(f"{name}: shape {shape} has no per-frame axis")
    return _PickledScalarStreamReader(stream, shape, out_dtype=out_dtype, name=name)
