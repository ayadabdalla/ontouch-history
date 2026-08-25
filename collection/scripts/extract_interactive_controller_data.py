import logging
import os
import struct
import zipfile
import zlib
from collections import deque
import numpy as np
import numpy.lib.format as npy_format
import cv2
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import glob
from omegaconf import OmegaConf

from core.frame_stream import UnsupportedFrameLayout, open_pickled_frame_stream

logger = logging.getLogger(__name__)

# Local file header (ZIP spec 4.3.7): signature + 26 bytes of fixed fields, then a
# variable-length filename and extra field. Deliberately excludes the central
# directory record format — recovery below never reads that, since a missing/
# truncated central directory is exactly the failure being recovered from.
_LOCAL_FILE_HEADER_SIG = b"PK\x03\x04"
_LOCAL_FILE_HEADER_STRUCT = "<HHHHHIIIHH"  # ver,flags,method,time,date,crc,csize,usize,nlen,elen
_LOCAL_FILE_HEADER_FIELDS_SIZE = struct.calcsize(_LOCAL_FILE_HEADER_STRUCT)
_ZIP64_EXTRA_TAG = 1
_ZIP64_SENTINEL = 0xFFFFFFFF


def _resolve_zip64_sizes(extra: bytes, csize: int, usize: int) -> Tuple[int, int]:
    """numpy's zip writer opts into force_zip64 for .npy members, so csize/usize in
    the fixed local header are often just the 0xFFFFFFFF sentinel with the real
    64-bit sizes stashed in a Zip64 extra-field record instead. Only the sentinel'd
    fields are present there, in (uncompressed, compressed) order — resolve them so
    the rest of recovery works of the true size, not the sentinel.
    """
    if csize != _ZIP64_SENTINEL and usize != _ZIP64_SENTINEL:
        return csize, usize
    pos = 0
    while pos + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, pos)
        block = extra[pos + 4: pos + 4 + size]
        if tag == _ZIP64_EXTRA_TAG:
            bpos = 0
            if usize == _ZIP64_SENTINEL and bpos + 8 <= len(block):
                usize = struct.unpack_from("<Q", block, bpos)[0]
                bpos += 8
            if csize == _ZIP64_SENTINEL and bpos + 8 <= len(block):
                csize = struct.unpack_from("<Q", block, bpos)[0]
            break
        pos += 4 + size
    return csize, usize


def _recover_corrupted_zip(path: Path) -> Path:
    """Rebuild a valid zip from whatever members survive a corrupted/truncated one.

    zipfile.ZipFile() refuses to open at all when the central directory (a footer at
    EOF) is missing or points past EOF — the standard failure mode for a recording
    process that got killed mid-write. Every member's *local* header, written right
    before its data, is independently self-describing: numpy's zip writer always
    seeks back and patches in the true compressed/uncompressed size once it knows
    them, rather than deferring to a trailing data descriptor. So everything up to
    the point of interruption can be read directly off local headers — only the
    member that was mid-write when the process died, plus anything queued after it,
    is actually gone.

    Writes a sibling `<name>.recovered.npz` containing the recovered members (a real
    zip, with a proper central directory rebuilt by the zipfile module) and returns
    its path. Raises zipfile.BadZipFile if nothing was recoverable.
    """
    raw = path.read_bytes()
    n = len(raw)
    recovered: Dict[str, bytes] = {}
    offset = 0

    while True:
        idx = raw.find(_LOCAL_FILE_HEADER_SIG, offset)
        if idx == -1:
            break

        fields_start = idx + len(_LOCAL_FILE_HEADER_SIG)
        fields_end = fields_start + _LOCAL_FILE_HEADER_FIELDS_SIZE
        if fields_end > n:
            logger.warning(f"{path.name}: truncated local file header at offset {idx}; stopping recovery.")
            break

        (_version, flags, method, _time, _date, crc, csize, usize,
         name_len, extra_len) = struct.unpack(_LOCAL_FILE_HEADER_STRUCT, raw[fields_start:fields_end])

        name_start = fields_end
        extra_start = name_start + name_len
        data_start = extra_start + extra_len
        if data_start > n:
            logger.warning(f"{path.name}: truncated header fields near offset {idx}; stopping recovery.")
            break
        name = raw[name_start:name_start + name_len].decode("utf-8", errors="replace")
        csize, usize = _resolve_zip64_sizes(raw[extra_start:data_start], csize, usize)

        if flags & 0x08:
            # Size deferred to a data descriptor after the data — not how numpy writes
            # .npz (it always knows the size upfront), and unrecoverable here without
            # scanning for the next signature, which risks false positives inside
            # arbitrary binary frame data. Skip past the header and keep scanning.
            logger.warning(f"{path.name}: member {name!r} uses a streamed data descriptor; skipping.")
            offset = data_start
            continue

        data_end = data_start + csize
        if data_end > n:
            logger.warning(
                f"{path.name}: member {name!r} truncated (needs {csize} bytes, "
                f"{n - data_start} available) — likely the member being written when the "
                f"process died. Stopping recovery here; anything after it is lost too."
            )
            break

        raw_member = raw[data_start:data_end]
        try:
            payload = zlib.decompressobj(-15).decompress(raw_member) if method == 8 else raw_member
        except zlib.error as e:
            logger.warning(f"{path.name}: member {name!r} failed to decompress ({e}); skipping.")
            offset = data_end
            continue

        if len(payload) != usize or zlib.crc32(payload) != crc:
            logger.warning(f"{path.name}: member {name!r} failed CRC/size check; skipping.")
            offset = data_end
            continue

        recovered[name] = payload
        offset = data_end

    if not recovered:
        raise zipfile.BadZipFile(f"{path}: no recoverable members found")

    recovered_path = path.with_suffix(".recovered" + path.suffix)
    with zipfile.ZipFile(recovered_path, "w") as zf:
        for name, payload in recovered.items():
            zf.writestr(name, payload)

    recovered_keys = sorted(name.removesuffix(".npy") for name in recovered)
    logger.warning(
        f"{path.name}: zip was corrupted/truncated. Recovered {len(recovered)} member(s) "
        f"{recovered_keys} into {recovered_path.name}."
    )
    return recovered_path


def _peek_npy_header(zf: zipfile.ZipFile, member: str) -> Tuple[Tuple[int, ...], np.dtype]:
    """Read only a zip member's .npy header (shape/dtype), without touching its data."""
    with zf.open(member) as f:
        version = npy_format.read_magic(f)
        if version == (1, 0):
            shape, _, dtype = npy_format.read_array_header_1_0(f)
        else:
            shape, _, dtype = npy_format.read_array_header_2_0(f)
    return shape, dtype


def _open_npy_data_stream(zf: zipfile.ZipFile, member: str) -> "zipfile.ZipExtFile":
    """Open a zip member positioned right after its .npy header, for sequential frame reads."""
    f = zf.open(member)
    version = npy_format.read_magic(f)
    if version == (1, 0):
        npy_format.read_array_header_1_0(f)
    else:
        npy_format.read_array_header_2_0(f)
    return f


class DataExporter(ABC):
    """Abstract base class for different data export strategies."""
    
    @abstractmethod
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export data to the specified path."""
        pass


# RealSense driver returns RGB; all others (orbbec, digit) return BGR.
# cv2.imwrite expects BGR, so RealSense color images need conversion before saving.
_RGB_COLOR_KEYS = {"rsD405_color_images", "rsD435_color_images"}

# Shared with the streaming dispatch below so it makes the same PNG-vs-raw-array call
# DataCollectionProcessor._get_exporter_for_data would make after a full load — key name
# wins over shape (e.g. "robot_poses" is (N,4,4): last dim 4 would otherwise look image-like).
_IMAGE_KEY_KEYWORDS = ('image', 'depth', 'color', 'rgb', 'camera', 'frame')
_NUMERIC_KEY_KEYWORDS = ('pose', 'position', 'joint', 'angle', 'gripper', 'width', 'scale', 'timestamp')


def _is_image_like(key: str, shape: Tuple[int, ...]) -> bool:
    """PNG-vs-raw-array call, matching the two-stage routing _get_exporter_for_data made
    after a full load: an image-keyword key (e.g. "depth") still only becomes PNGs if its
    shape is actually image-shaped (ImageExporter.export's own check) — "orbbec_depth_data"
    at (N,H,W) has no channel dim, so it stays raw despite matching "depth". A numeric-keyword
    key (e.g. "pose") is always raw, regardless of shape — NumericDataExporter never checks it.
    """
    key_lower = key.lower()
    if any(kw in key_lower for kw in _IMAGE_KEY_KEYWORDS):
        return len(shape) == 4 or (len(shape) == 3 and shape[-1] in (1, 3, 4))
    if any(kw in key_lower for kw in _NUMERIC_KEY_KEYWORDS):
        return False
    return len(shape) == 4 or (
        len(shape) == 3 and shape[-1] in (1, 3, 4) and all(d > 10 for d in shape[:2])
    )


class ImageExporter(DataExporter):
    """Strategy for exporting image data."""

    # Hard cap, not just a fallback: os.cpu_count() reports the HOST's core count
    # even inside the devcontainer (rootless dockerd here has no cpuset support,
    # so nothing fences the container's threads off from the same user-session
    # cgroup dockerd itself lives in). Defaulting to all 128 host cores has taken
    # dockerd down before; keep the default modest regardless of host size.
    _DEFAULT_MAX_WORKERS = 8

    def __init__(self, max_workers: Optional[int] = None, png_compression: int = 1):
        self.max_workers = max_workers or self._DEFAULT_MAX_WORKERS
        self.png_compression = png_compression

    def _to_bgr(self, img: np.ndarray, key: str) -> np.ndarray:
        if key in _RGB_COLOR_KEYS and img.ndim == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    def _write_frame(self, img_path: Path, img: np.ndarray, key: str) -> None:
        # Conversion happens here, inside the worker, so only `max_workers` frames
        # are converted-and-resident at once instead of the whole recording at once.
        if img.dtype == object:
            # save_recordings() saves these keys as dtype=object unconditionally (to
            # tolerate the odd None frame mixed in), so even a fully-captured recording
            # arrives here boxed per-pixel instead of a real uint8 array. cv2.imwrite
            # rejects object dtype outright ("Bad argument" / "data type = object is
            # not supported") — recast to the real dtype before writing.
            img = img.astype(np.uint8)
        img = self._to_bgr(img, key)
        cv2.imwrite(str(img_path), img, [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression])

    def _export_frames(self, frames, output_path: Path, key: str) -> None:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [
                pool.submit(self._write_frame, output_path / f"{i:05d}.png", img, key)
                for i, img in enumerate(frames)
            ]
            for future in futures:
                future.result()

    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export image arrays as PNG files."""
        if isinstance(data, np.ndarray):
            if data.ndim == 4 or (data.ndim == 3 and data.shape[-1] in [1, 3, 4]):
                self._export_frames(data, output_path, key)
            else:
                np.save(output_path / f"{key}.npy", data)
        elif isinstance(data, list):
            frames = [item for item in data if isinstance(item, np.ndarray) and item.ndim >= 2 and item.shape[-1] in [1, 3, 4]]
            self._export_frames(frames, output_path, key)


class StreamingArrayExporter:
    """Exports a large per-frame array straight from the compressed .npz member.

    NpzFile decompresses an entire key in one shot on first access (`collection_set[key]`).
    On real recordings the full-resolution color/depth keys are tens of GB once decompressed
    (e.g. orbbec_depth_data: 18GB), which is what was crashing the container even after
    ImageExporter's worker cap — that cap only bounds the write side, not this one-shot
    decompression. This reads the same .npy payload sequentially in frame-sized chunks
    instead, so peak memory is a handful of frames, not the whole key.

    Both on-disk layouts stream. Plain-dtype frames are fixed-width, so they're sliced
    straight off the decompressed byte stream. Object-dtype frames can't be — the whole
    key is a single pickle — but its elements are self-delimiting scalar opcodes, so
    core.frame_stream walks them a frame at a time instead. That second path matters
    more than the first: save_recordings() boxes per-frame keys as dtype=object
    unconditionally (to tolerate the odd None frame) and numpy broadcasts the boxing
    down to *per-pixel* objects, so unpickling a depth key whole costs tens of GB of
    PyObjects — far worse than its 15 GB on disk.
    """

    # Object-dtype elements have no single native dtype (a depth frame alternates between
    # BININT1/BININT2 opcodes pixel by pixel), so the decoder needs one chosen up front.
    # uint8 for keys written out as PNGs — the values are pixels, and it matches the
    # .astype(np.uint8) ImageExporter already does on this dtype. float32 for raw arrays:
    # that's what open_frame_reader hands its callers for these files today, so nothing
    # downstream sees different values. It also makes the output a *plain* array, i.e.
    # mmap-able and ~2x smaller than the ~9-bytes-per-element pickle it replaces.
    _PICKLED_IMAGE_DTYPE = np.uint8
    _PICKLED_ARRAY_DTYPE = np.float32

    def __init__(self, max_workers: Optional[int] = None, png_compression: int = 1):
        self.max_workers = max_workers or ImageExporter._DEFAULT_MAX_WORKERS
        self.png_compression = png_compression

    def export(self, zf: zipfile.ZipFile, member: str, shape: Tuple[int, ...],
               dtype: np.dtype, output_path: Path, key: str) -> None:
        if dtype == np.dtype("O"):
            self._export_pickled(zf, member, shape, output_path, key)
        else:
            self._export_plain(zf, member, shape, dtype, output_path, key)

    def _export_plain(self, zf: zipfile.ZipFile, member: str, shape: Tuple[int, ...],
                      dtype: np.dtype, output_path: Path, key: str) -> None:
        num_frames = shape[0]
        frame_shape = shape[1:]
        frame_nbytes = dtype.itemsize * int(np.prod(frame_shape))
        is_image_like = _is_image_like(key, shape)

        f = _open_npy_data_stream(zf, member)
        try:
            if is_image_like:
                self._stream_to_png(f, num_frames, frame_shape, dtype, frame_nbytes, output_path, key)
            else:
                self._stream_to_npy(f, num_frames, frame_shape, dtype, frame_nbytes, output_path, key)
        finally:
            f.close()

    def _export_pickled(self, zf: zipfile.ZipFile, member: str, shape: Tuple[int, ...],
                        output_path: Path, key: str) -> None:
        is_image_like = _is_image_like(key, shape)
        out_dtype = self._PICKLED_IMAGE_DTYPE if is_image_like else self._PICKLED_ARRAY_DTYPE
        # Raises UnsupportedFrameLayout before writing anything if the elements turn out
        # not to be scalars (e.g. an array of per-frame dicts), so the caller can fall
        # back to a full load without half an export left on disk.
        with zf.open(member) as raw, open_pickled_frame_stream(
                raw, shape, out_dtype=out_dtype, name=member) as reader:
            if is_image_like:
                self._pickled_to_png(reader, output_path, key)
            else:
                self._pickled_to_npy(reader, output_path, key)

    def _write_frame(self, img_path: Path, frame: np.ndarray, key: str) -> None:
        if key in _RGB_COLOR_KEYS and frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression])

    # --- the two sinks, shared by both source layouts ------------------------

    def _frames_to_png(self, frames, output_path: Path, key: str) -> None:
        # Reading is sequential (single deflate stream) regardless of worker count; the pool
        # only parallelizes PNG encode+write. Bound in-flight frames so a slow write side can't
        # let the reader race ahead and buffer the whole recording in memory again.
        max_inflight = self.max_workers * 2
        pending: deque = deque()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for i, frame in frames:
                pending.append(pool.submit(self._write_frame, output_path / f"{i:05d}.png", frame, key))
                if len(pending) >= max_inflight:
                    pending.popleft().result()
            while pending:
                pending.popleft().result()

    def _frames_to_npy(self, blocks, num_frames: int, frame_shape: Tuple[int, ...],
                       dtype: np.dtype, output_path: Path, key: str) -> None:
        # A plain sequential file write, not np.lib.format.open_memmap: an mmap'd write maps
        # pages into THIS process's address space, so touched pages count toward its RSS even
        # though they're just reclaimable page cache — on an 18GB depth array that alone showed
        # up as an 18GB "peak RSS" with no live array behind it. write() copies into the kernel's
        # page cache without mapping it into our address space, so it isn't attributed here.
        header = {
            "shape": (num_frames,) + tuple(frame_shape),
            "fortran_order": False,
            "descr": npy_format.dtype_to_descr(dtype),
        }
        with open(output_path / f"{key}.npy", "wb") as out:
            npy_format.write_array_header_1_0(out, header)
            for block in blocks:
                out.write(block)

    # --- plain dtype: fixed-width frames, sliced off the byte stream ---------

    def _stream_to_png(self, f, num_frames: int, frame_shape: Tuple[int, ...], dtype: np.dtype,
                        frame_nbytes: int, output_path: Path, key: str) -> None:
        def frames():
            for i in range(num_frames):
                buf = f.read(frame_nbytes)
                yield i, np.frombuffer(buf, dtype=dtype).reshape(frame_shape)

        self._frames_to_png(frames(), output_path, key)

    def _stream_to_npy(self, f, num_frames: int, frame_shape: Tuple[int, ...], dtype: np.dtype,
                        frame_nbytes: int, output_path: Path, key: str) -> None:
        blocks = (f.read(frame_nbytes) for _ in range(num_frames))
        self._frames_to_npy(blocks, num_frames, frame_shape, dtype, output_path, key)

    # --- object dtype: one pickle, walked a frame at a time ------------------

    def _pickled_to_png(self, reader, output_path: Path, key: str) -> None:
        self._frames_to_png(reader.iter_frames(), output_path, key)

    def _pickled_to_npy(self, reader, output_path: Path, key: str) -> None:
        # Writes a plain-dtype .npy, not the object array that came in — the boxing is
        # exactly what made this key unreadable, and every consumer already goes through
        # open_frame_reader (or mmap), both of which prefer the plain form.
        blocks = (frame.tobytes() for _, frame in reader.iter_frames())
        self._frames_to_npy(blocks, reader.num_frames, reader.frame_shape,
                            reader.dtype, output_path, key)


class NumericDataExporter(DataExporter):
    """Strategy for exporting numeric data."""
    
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export numeric data as NPY files."""
        if isinstance(data, (np.ndarray, list)):
            np.save(output_path / f"{key}.npy", data)


class TextDataExporter(DataExporter):
    """Strategy for exporting text/scalar data."""
    
    def export(self, data: Any, output_path: Path, key: str) -> None:
        """Export text data as text files."""
        with open(output_path / f"{key}.txt", 'w') as f:
            f.write(str(data))


class ImageDisplayer:
    """Handles image display operations with filtering capabilities."""
    
    def __init__(self, grip_threshold: float = 0.9):
        self.grip_threshold = grip_threshold
    
    def display_filtered_images(self, 
                              rs1_images: Optional[np.ndarray] = None, 
                              rs2_images: Optional[np.ndarray] = None, 
                              orbbec_images: Optional[np.ndarray] = None, 
                              digit_right_frames: Optional[np.ndarray] = None,
                              digit_left_frames: Optional[np.ndarray] = None,
                              grips: Optional[np.ndarray] = None) -> None:
        """Display images where grip value is below threshold."""
        # Determine which images are available and non-empty
        available_images = [
            img for img in [rs1_images, rs2_images, orbbec_images, digit_right_frames, digit_left_frames] 
            if img is not None and len(img) > 0
        ]
        
        if not available_images:
            print("No valid image data available for display.")
            return
        
        # Use the length of the first available image array
        num_frames = len(available_images[0])
        
        # If no grip data, display all frames
        if grips is None:
            print("No grip data available. Displaying all frames.")
            grips = np.zeros(num_frames)  # Will pass grip threshold check
        
        for i in range(num_frames):
            # Check grip threshold if grip data is available
            if grips is None or i >= len(grips) or grips[i] <= self.grip_threshold:
                self._display_image_set(
                    rs1_images[i] if rs1_images is not None and i < len(rs1_images) else None,
                    rs2_images[i] if rs2_images is not None and i < len(rs2_images) else None, 
                    orbbec_images[i] if orbbec_images is not None and i < len(orbbec_images) else None,
                    digit_right_frames[i] if digit_right_frames is not None and i < len(digit_right_frames) else None,
                    digit_left_frames[i] if digit_left_frames is not None and i < len(digit_left_frames) else None,
                    i
                )
    
    def _display_image_set(self, 
                          img_rs1: Optional[np.ndarray], 
                          img_rs2: Optional[np.ndarray], 
                          img_orbbec: Optional[np.ndarray], 
                          img_digit_1: Optional[np.ndarray],
                          img_digit_2: Optional[np.ndarray],
                          index: int) -> None:
        """Display a set of images for a given index."""
        if img_rs1 is not None:
            img_rs1_rgb = cv2.cvtColor(img_rs1, cv2.COLOR_BGR2RGB)
            cv2.imshow("rs1_image", img_rs1_rgb)
            cv2.waitKey(0)
        
        if img_rs2 is not None:
            img_rs2_rgb = cv2.cvtColor(img_rs2, cv2.COLOR_BGR2RGB)
            cv2.imshow("rs2_image", img_rs2_rgb)
            cv2.waitKey(0)
        
        if img_orbbec is not None:
            cv2.imshow("orbbec_image", img_orbbec)
            cv2.waitKey(0)

        if img_digit_1 is not None:
            img_digit_1_rgb = cv2.cvtColor(img_digit_1, cv2.COLOR_BGR2RGB)
            cv2.imshow("digit_1_image", img_digit_1_rgb)
            cv2.waitKey(0)
        
        if img_digit_2 is not None:
            img_digit_2_rgb = cv2.cvtColor(img_digit_2, cv2.COLOR_BGR2RGB)
            cv2.imshow("digit_2_image", img_digit_2_rgb)
            cv2.waitKey(0)
        
        print(f"Image index: {index}")
        cv2.waitKey(0)


class DataVerifier:
    """Verifies exported data by reading it back and comparing with original."""
    
    def __init__(self, original_data, output_base):
        self.original_data = original_data
        self.output_base = output_base
        self.verification_results = {}
    
    def verify_all_exports(self) -> Dict[str, Dict[str, Any]]:
        """Verify all exported data and return detailed results."""
        print("\n=== DATA VERIFICATION ===")
        
        for key, original in self.original_data.items():
            print(f"\nVerifying: {key}")
            key_dir = self.output_base / key
            
            if not key_dir.exists():
                self.verification_results[key] = {
                    'status': 'FAILED',
                    'error': 'Export directory not found',
                    'details': None
                }
                print(f"  ❌ FAILED: Export directory not found")
                continue
            
            try:
                verification_result = self._verify_key_data(key, original, key_dir)
                self.verification_results[key] = verification_result
                
                if verification_result['status'] == 'PASSED':
                    print(f"  ✅ PASSED: {verification_result['summary']}")
                else:
                    print(f"  ❌ FAILED: {verification_result['error']}")
                    if 'details' in verification_result:
                        print(f"     Details: {verification_result['details']}")
                        
            except Exception as e:
                self.verification_results[key] = {
                    'status': 'ERROR',
                    'error': f'Verification error: {str(e)}',
                    'details': None
                }
                print(f"  ⚠️  ERROR: {str(e)}")
        
        self._print_verification_summary()
        return self.verification_results
    
    def _verify_key_data(self, key: str, original: Any, key_dir: Path) -> Dict[str, Any]:
        """Verify exported data for a specific key."""
        # Determine export type based on files in directory
        png_files = list(key_dir.glob("*.png"))
        npy_files = list(key_dir.glob("*.npy"))
        txt_files = list(key_dir.glob("*.txt"))
        
        if png_files:
            return self._verify_image_export(key, original, png_files)
        elif npy_files:
            return self._verify_numpy_export(key, original, npy_files)
        elif txt_files:
            return self._verify_text_export(key, original, txt_files)
        else:
            return {
                'status': 'FAILED',
                'error': 'No recognized export files found',
                'details': f'Found files: {list(key_dir.iterdir())}'
            }
    
    def _verify_image_export(self, key: str, original: Any, png_files: List[Path]) -> Dict[str, Any]:
        """Verify PNG image exports."""
        png_files.sort()  # Ensure consistent ordering
        
        if isinstance(original, np.ndarray):
            if original.ndim == 4:  # Multiple images (N, H, W, C)
                if len(png_files) != len(original):
                    return {
                        'status': 'FAILED',
                        'error': f'Count mismatch: {len(png_files)} files vs {len(original)} original images',
                        'details': None
                    }
                
                # Sample verification (check first, middle, last images)
                indices_to_check = [0, len(original)//2, len(original)-1] if len(original) > 2 else [0]
                mismatches = []
                
                for idx in indices_to_check:
                    if idx < len(png_files):
                        loaded_img = cv2.imread(str(png_files[idx]), cv2.IMREAD_UNCHANGED)
                        if not np.array_equal(loaded_img, original[idx]):
                            mismatches.append(f"Image {idx}")
                
                if mismatches:
                    return {
                        'status': 'FAILED',
                        'error': f'Content mismatch in images: {", ".join(mismatches)}',
                        'details': None
                    }
                
                return {
                    'status': 'PASSED',
                    'summary': f'{len(png_files)} images exported correctly',
                    'details': {
                        'file_count': len(png_files),
                        'original_shape': original.shape,
                        'sample_checks': len(indices_to_check)
                    }
                }
            
            elif original.ndim == 3:
                if original.shape[-1] in [1, 3, 4]:  # Single image (H, W, C)
                    if len(png_files) != 1:
                        return {
                            'status': 'FAILED',
                            'error': f'Expected 1 file for single image, got {len(png_files)}',
                            'details': None
                        }
                    loaded_img = cv2.imread(str(png_files[0]), cv2.IMREAD_UNCHANGED)
                    if np.array_equal(loaded_img, original):
                        return {
                            'status': 'PASSED',
                            'summary': 'Single image exported correctly',
                            'details': {'original_shape': original.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Single image content mismatch',
                            'details': None
                        }
                else:  # Multiple grayscale images (N, H, W)
                    if len(png_files) != original.shape[0]:
                        return {
                            'status': 'FAILED',
                            'error': f'Count mismatch: {len(png_files)} files vs {original.shape[0]} images',
                            'details': None
                        }
                    
                    # Sample check
                    sample_idx = 0
                    loaded_img = cv2.imread(str(png_files[sample_idx]), cv2.IMREAD_UNCHANGED)
                    if np.array_equal(loaded_img, original[sample_idx]):
                        return {
                            'status': 'PASSED',
                            'summary': f'{len(png_files)} grayscale images exported correctly',
                            'details': {'original_shape': original.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Grayscale image content mismatch',
                            'details': None
                        }
            
            elif original.ndim == 2:  # Single grayscale image
                if len(png_files) != 1:
                    return {
                        'status': 'FAILED',
                        'error': f'Expected 1 file for single grayscale image, got {len(png_files)}',
                        'details': None
                    }
                loaded_img = cv2.imread(str(png_files[0]), cv2.IMREAD_UNCHANGED)
                if np.array_equal(loaded_img, original):
                    return {
                        'status': 'PASSED',
                        'summary': 'Single grayscale image exported correctly',
                        'details': {'original_shape': original.shape}
                    }
                else:
                    return {
                        'status': 'FAILED',
                        'error': 'Grayscale image content mismatch',
                        'details': None
                    }
        
        return {
            'status': 'FAILED',
            'error': f'Unsupported original data type/shape for image verification: {type(original)}, {getattr(original, "shape", "N/A")}',
            'details': None
        }
    
    def _verify_numpy_export(self, key: str, original: Any, npy_files: List[Path]) -> Dict[str, Any]:
        """Verify NPY file exports."""
        if len(npy_files) == 1 and npy_files[0].name == f"{key}.npy":
            # Single .npy file export
            loaded_data = np.load(npy_files[0],allow_pickle=True)
            if isinstance(original, np.ndarray):
                if np.array_equal(loaded_data, original):
                    return {
                        'status': 'PASSED',
                        'summary': f'Numpy data exported correctly (shape: {original.shape})',
                        'details': {'original_shape': original.shape, 'loaded_shape': loaded_data.shape}
                    }
                else:
                    return {
                        'status': 'FAILED',
                        'error': 'Numpy array content mismatch',
                        'details': {
                            'original_shape': original.shape,
                            'loaded_shape': loaded_data.shape,
                            'original_dtype': original.dtype,
                            'loaded_dtype': loaded_data.dtype
                        }
                    }
            else:
                # For non-numpy original data, convert and compare
                try:
                    original_array = np.array(original)
                    if np.array_equal(loaded_data, original_array):
                        return {
                            'status': 'PASSED',
                            'summary': f'Data converted to numpy and exported correctly',
                            'details': {'loaded_shape': loaded_data.shape}
                        }
                    else:
                        return {
                            'status': 'FAILED',
                            'error': 'Converted numpy data content mismatch',
                            'details': None
                        }
                except Exception as e:
                    return {
                        'status': 'FAILED',
                        'error': f'Could not verify non-numpy data: {str(e)}',
                        'details': None
                    }
        else:
            # Multiple .npy files (list export)
            if not isinstance(original, list):
                return {
                    'status': 'FAILED',
                    'error': f'Expected list for multiple .npy files, got {type(original)}',
                    'details': None
                }
            
            if len(npy_files) != len(original):
                return {
                    'status': 'FAILED',
                    'error': f'Count mismatch: {len(npy_files)} files vs {len(original)} original items',
                    'details': None
                }
            
            # Sample verification
            npy_files.sort()
            sample_idx = 0
            loaded_item = np.load(npy_files[sample_idx])
            original_item = np.array(original[sample_idx]) if not isinstance(original[sample_idx], np.ndarray) else original[sample_idx]
            
            if np.array_equal(loaded_item, original_item):
                return {
                    'status': 'PASSED',
                    'summary': f'{len(npy_files)} numpy items exported correctly',
                    'details': {'file_count': len(npy_files)}
                }
            else:
                return {
                    'status': 'FAILED',
                    'error': 'List item content mismatch',
                    'details': None
                }
    
    def _verify_text_export(self, key: str, original: Any, txt_files: List[Path]) -> Dict[str, Any]:
        """Verify text file exports."""
        if len(txt_files) == 1 and txt_files[0].name == f"{key}.txt":
            # Single text file
            with open(txt_files[0], 'r') as f:
                loaded_content = f.read()
            
            if loaded_content == str(original):
                return {
                    'status': 'PASSED',
                    'summary': 'Text data exported correctly',
                    'details': {'content_length': len(loaded_content)}
                }
            else:
                return {
                    'status': 'FAILED',
                    'error': 'Text content mismatch',
                    'details': {
                        'original_length': len(str(original)),
                        'loaded_length': len(loaded_content)
                    }
                }
        else:
            return {
                'status': 'FAILED',
                'error': f'Unexpected text file structure: {[f.name for f in txt_files]}',
                'details': None
            }
    
    def _print_verification_summary(self):
        """Print overall verification summary."""
        total = len(self.verification_results)
        passed = sum(1 for result in self.verification_results.values() if result['status'] == 'PASSED')
        failed = sum(1 for result in self.verification_results.values() if result['status'] == 'FAILED')
        errors = sum(1 for result in self.verification_results.values() if result['status'] == 'ERROR')
        
        print(f"\n=== VERIFICATION SUMMARY ===")
        print(f"Total keys: {total}")
        print(f"✅ Passed: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"⚠️  Errors: {errors}")
        print(f"Success rate: {passed/total*100:.1f}%" if total > 0 else "N/A")
    """Main processor class using Template Method pattern."""

def _summarize_depth_scale(val: Any) -> Any:
    """One-line summary of a per-frame depth-scale key, for logging only.

    The recorder allocates every camera's slots up front and appends one entry per frame
    regardless of which cameras are actually present, so a camera absent from the session
    (not in `metadata["cameras_used"]`) leaves an all-`None` object array behind. Guard that
    case before doing anything ordered: `np.unique` sorts, and `None < None` is a TypeError.
    Partial `None`s mean dropped frames on a camera that was present — report those too.
    """
    if not isinstance(val, np.ndarray):
        return val
    flat = np.asarray(val).ravel().tolist()
    values = [v for v in flat if v is not None]
    if not values:
        return "all None (camera absent from this recording)"
    uniq = sorted(set(values))
    summary = float(uniq[0]) if len(uniq) == 1 else f"{len(uniq)} distinct, first={float(uniq[0])}"
    if len(values) < len(flat):
        summary = f"{summary} ({len(flat) - len(values)}/{len(flat)} frames None)"
    return summary


class DataCollectionProcessor:
    """Main processor class using Template Method pattern."""
    
    def __init__(self, collection_dir: str, file_name: str, display: bool = False,
                 export_workers: Optional[int] = None, png_compression: int = 1):
        self.collection_dir = Path(collection_dir)
        self.file_name = file_name
        self.collection_path = self.collection_dir / file_name
        self.output_base = self.collection_dir / f"{file_name.split('/')[-2]}/extracted_{file_name.split('.')[0].split('/')[-1]}"
        self.collection_set: Optional[Dict[str, Any]] = None
        self.display = display

        # Initialize exporters (Strategy Pattern)
        self.exporters = {
            'image': ImageExporter(max_workers=export_workers, png_compression=png_compression),
            'numeric': NumericDataExporter(),
            'text': TextDataExporter()
        }
        self.streaming_exporter = StreamingArrayExporter(max_workers=export_workers, png_compression=png_compression)

        self.displayer = ImageDisplayer()
    
    def process(self) -> None:
        """Template method defining the processing workflow."""
        self._validate_file()
        self._load_data()
        self._create_output_directory()
        self._print_data_info()
        self._display_images()
        self._cleanup()
    
    def _validate_file(self) -> None:
        if not self.collection_path.is_file():
            raise FileNotFoundError(f"File not found: {self.collection_path}")
        logger.info(f"Collection path: {self.collection_path}")
    
    def _load_data(self) -> None:
        try:
            self.collection_set = np.load(str(self.collection_path), allow_pickle=True)
        except (zipfile.BadZipFile, EOFError) as e:
            logger.warning(
                f"{self.collection_path.name}: failed to open as a valid zip ({e}); "
                f"attempting best-effort recovery of intact members."
            )
            # Repoint at the recovered file for the rest of the pipeline (export_data
            # opens self.collection_path directly too), so both stay consistent.
            self.collection_path = _recover_corrupted_zip(self.collection_path)
            self.collection_set = np.load(str(self.collection_path), allow_pickle=True)
    
    def _create_output_directory(self) -> None:
        """Create output directory structure."""
        self.output_base.mkdir(exist_ok=True)
    
    def _print_data_info(self) -> None:
        """Print information about loaded data."""
        if not self.collection_set:
            return
        
        for scale_key in ['rsD405_depth_scale', 'rsD435_depth_scale']:
            if scale_key in self.collection_set:
                val = self.collection_set[scale_key]
                logger.info(f"{scale_key}: {_summarize_depth_scale(val)}")
    
    def _display_images(self) -> None:
        """Display images using the ImageDisplayer."""
        if not self.collection_set:
            return

        # Bail before touching any key: NpzFile.get() falls back to __getitem__, which fully
        # decompresses that key. main() always runs with display=False, so unconditionally
        # `.get()`-ing every image key here was fully materializing all of them (color +
        # digit frames) at once before export_data() ever ran — tens of GB simultaneously
        # resident on real recordings, independent of how export_data() itself is written.
        if not self.display:
            return

        # Get available image data (flexible - doesn't require all keys)
        rs1_images = self.collection_set.get('rsD405_color_images')
        rs2_images = self.collection_set.get('rsD435_color_images') 
        orbbec_images = self.collection_set.get('orbbec_color_images')
        digit_right_frames = self.collection_set.get('digit_right_frames')
        digit_left_frames = self.collection_set.get('digit_left_frames')
        grips = self.collection_set.get('gripper_widths')

        self.displayer.display_filtered_images(
            rs1_images=rs1_images,
            rs2_images=rs2_images,
            orbbec_images=orbbec_images,
            digit_right_frames=digit_right_frames,
            digit_left_frames=digit_left_frames,
            grips=grips
        )

    def _cleanup(self) -> None:
        """Clean up resources."""
        cv2.destroyAllWindows()

    def close(self) -> None:
        """Release the underlying NPZ file handle. Call after export_data(), not before."""
        if self.collection_set is not None:
            self.collection_set.close()
            self.collection_set = None
    
    def export_data(self) -> None:
        """Export all data to disk using appropriate strategies."""
        if not self.collection_set:
            logger.warning("No data loaded. Run process() first.")
            return

        with zipfile.ZipFile(self.collection_path) as zf:
            for key in self.collection_set.files:
                logger.debug(f"Exporting key: {key}")
                key_dir = self.output_base / key
                key_dir.mkdir(exist_ok=True)

                member = f"{key}.npy"
                shape, dtype = _peek_npy_header(zf, member)

                # Anything with a leading frame axis (ndim>=3) streams straight from the zip
                # member, object dtype included. Low-rank keys (poses, timestamps, scalars)
                # are small — load those the normal way.
                if len(shape) >= 3:
                    logger.debug(f"  -> streaming export for {key}: shape={shape} dtype={dtype}")
                    try:
                        self.streaming_exporter.export(zf, member, shape, dtype, key_dir, key)
                        continue
                    except UnsupportedFrameLayout as e:
                        # Object elements that aren't plain scalars — a per-frame dict or
                        # ndarray needs a real unpickler. Raised before anything is written.
                        logger.warning(f"{key}: not streamable ({e}); falling back to a full load.")

                data = self.collection_set[key]
                exporter = self._get_exporter_for_data(data, key)
                exporter.export(data, key_dir, key)
    
    def _get_exporter_for_data(self, data: Any, key: str = "") -> DataExporter:
        """Determine appropriate exporter strategy based on data type and key name."""
        # First check if key name suggests data type
        key_lower = key.lower()

        # Key-based detection (more reliable)
        if any(keyword in key_lower for keyword in _IMAGE_KEY_KEYWORDS):
            logger.debug(f"  -> Detected as IMAGE data based on key: {key}")
            return self.exporters['image']
        elif any(keyword in key_lower for keyword in _NUMERIC_KEY_KEYWORDS):
            logger.debug(f"  -> Detected as NUMERIC data based on key: {key}")
            return self.exporters['numeric']

        if isinstance(data, np.ndarray):
            logger.debug(f"  -> Shape-based detection for {key}: shape={data.shape}, ndim={data.ndim}")
            if (data.ndim == 4 or
                (data.ndim == 3 and data.shape[-1] in [1, 3, 4] and
                 all(dim > 10 for dim in data.shape[:2])) or
                data.ndim == 2):
                logger.debug(f"  -> Detected as IMAGE data based on shape")
                return self.exporters['image']
            else:
                logger.debug(f"  -> Detected as NUMERIC data based on shape")
                return self.exporters['numeric']
        elif isinstance(data, list) and data and isinstance(data[0], np.ndarray):
            first_item = data[0]
            logger.debug(f"  -> List detection for {key}: first_item.shape={first_item.shape}")
            if (first_item.ndim >= 2 and
                first_item.shape[-1] in [1, 3, 4] and
                all(dim > 10 for dim in first_item.shape[:2])):
                logger.debug(f"  -> Detected as IMAGE data (list)")
                return self.exporters['image']
            else:
                logger.debug(f"  -> Detected as NUMERIC data (list)")
                return self.exporters['numeric']
        else:
            logger.debug(f"  -> Detected as TEXT data")
            return self.exporters['text']
    
    def print_detailed_info(self) -> None:
        """Print detailed information about all keys in the dataset."""
        if not self.collection_set:
            print("No data loaded. Run process() first.")
            return
        
        for key, data in self.collection_set.items():
            shape_info = getattr(data, 'shape', 'N/A')
            print(f"Key: {key}, Type: {type(data)}, Shape: {shape_info}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = OmegaConf.load(Path(__file__).parent.parent / "cfg" / "data_extraction.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())
    collection_dir = cfg.collection_dir
    overwrite = OmegaConf.select(cfg, "overwrite", default=True)
    export_workers = OmegaConf.select(cfg, "export_workers", default=None)
    png_compression = OmegaConf.select(cfg, "png_compression", default=1)

    file_names = []
    for root, dirs, files in os.walk(collection_dir):
        for f in files:
            if (f.endswith('.npz') and f != 'contact_depth_patches_index.npz'  # contact_depth_patches_index.npz lives in contact_depth_patches/ — not a recording NPZ
                    and not f.endswith('.recovered.npz')):  # output of _recover_corrupted_zip, not a fresh recording
                extracted_folder_name = f"extracted_{f.split('.')[0]}"
                extracted_folder_path = os.path.join(root, extracted_folder_name)
                if overwrite or not os.path.isdir(extracted_folder_path):
                    full_path = os.path.join(f"{root.split('/')[-1]}", f)
                    file_names.append(full_path)

    file_names.sort()

    if not file_names:
        logger.warning(f"No .npz files to process in {collection_dir} (overwrite={overwrite}).")
        return

    logger.info(f"Found {len(file_names)} file(s) to process.")

    errors: list[tuple[str, Exception]] = []
    for file_name in file_names:
        logger.info(f"--- Processing: {file_name} ---")
        processor = DataCollectionProcessor(
            collection_dir, file_name, display=False,
            export_workers=export_workers, png_compression=png_compression,
        )
        try:
            processor.process()
            processor.export_data()
            logger.info(f"Done: {file_name}")
        except Exception as e:
            logger.error(f"Failed: {file_name}: {e}", exc_info=True)
            errors.append((file_name, e))
        finally:
            processor.close()

    logger.info("=" * 60)
    if errors:
        logger.error(f"Completed with {len(errors)}/{len(file_names)} failure(s):")
        for fname, err in errors:
            logger.error(f"  {fname}: {err}")
    else:
        logger.info(f"All {len(file_names)} file(s) extracted successfully.")


if __name__ == "__main__":
    main()