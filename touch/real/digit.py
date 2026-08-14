from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import threading
import time
import traceback
from typing import Optional, Tuple

import cv2
import numpy as np

from digit_interface import Digit
from touch.base import TactileSensorInterface
from touch.preprocessing.base import PreprocessingInterface

try:
    import pyudev
    _HAS_PYUDEV = True
except Exception:
    _HAS_PYUDEV = False

_RECONNECT_BASE_DELAY = 0.5
_RECONNECT_MAX_DELAY  = 5.0
_STALE_WINDOW_SEC     = 1.0
_FRAME_NONE_BUDGET    = 5
_CAP_WAIT_TIMEOUT_SEC = 5.0
_ROLL_SHIFT_TOL_ROWS  = 8     # row-profile shift beyond this → frame considered rolled
_ROLL_BUDGET          = 10     # consecutive rolled frames before stream reinit
_ROLL_REF_EMA         = 0.02  # reference profile update rate on good frames


def _axis_profiles(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean intensity per row and per column — cheap 1-D signatures of the frame layout.

    Both axes are needed: digit_interface delivers portrait-transposed frames,
    so a native scan-line slip on the USB stream appears as a shift along the
    delivered frame's columns, not its rows.
    """
    return (frame.mean(axis=(1, 2)).astype(np.float32),
            frame.mean(axis=(0, 2)).astype(np.float32))


def _circular_row_shift(profile: np.ndarray, ref: np.ndarray) -> int:
    """Circular row shift that best aligns profile to ref (FFT cross-correlation).

    A corrupted ("rolled") frame is the same image circularly shifted by the
    number of bytes lost on the USB stream — its row profile matches the
    reference at a nonzero shift. Genuine gel contact changes the profile
    locally but keeps the best alignment at shift 0.
    """
    a = profile - profile.mean()
    b = ref - ref.mean()
    corr = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n=len(a))
    shift = int(np.argmax(corr))
    if shift > len(a) // 2:
        shift -= len(a)
    return shift


def _fingerprint(frame: np.ndarray) -> str:
    try:
        return hashlib.sha1(frame.view(memoryview)).hexdigest()
    except Exception:
        try:
            return hashlib.sha1(frame.tobytes()).hexdigest()
        except Exception:
            return f"{frame.shape}-{np.sum(frame)}"


class DigitSensor(TactileSensorInterface):
    """
    DIGIT tactile sensor driver with auto-reconnect and stale-frame detection.

    Call connect() before use. Reconnects automatically on USB drop or stuck stream.

    Capture runs on a dedicated background thread that drains the camera at its
    native frame rate; get_frame() just returns whatever that thread most recently
    captured. This decouples acquisition from the caller — a slow consumer (e.g.
    one running GPU model inference between reads) would otherwise let frames pile
    up in the V4L2 buffer faster than it consumes them, and since DIGIT streams raw
    (non-MJPEG) frames with no per-frame resync marker, a backlog that grows enough
    to drop/corrupt a packet shows up as the image rolling rather than a clean stale
    frame. Mirrors the capture/publish split in touch/real/scripts/digit_zmq_server.py.
    """

    def __init__(
        self,
        serial: str,
        name: Optional[str] = None,
        preprocessing: Optional[PreprocessingInterface] = None,
        intensity_rgb: Optional[Tuple[int, int, int]] = None,
        capture_cpu: Optional[int] = None,
        fps: Optional[int] = None,
        detect_roll: bool = True,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._serial = serial
        self._name = name or serial
        self._digit: Optional[Digit] = None
        self._intensity_rgb: Optional[Tuple[int, int, int]] = intensity_rgb
        self._capture_cpu = capture_cpu
        self._fps = fps
        self._detect_roll = detect_roll
        self._udev_ctx = None
        if _HAS_PYUDEV:
            try:
                self._udev_ctx = pyudev.Context()
            except Exception:
                pass

        # Capture cache: _capture_loop writes here; _get_raw_frame reads it.
        self._cap_frame: Optional[np.ndarray] = None
        self._cap_cond = threading.Condition()
        self._running = False
        self._cap_thread: Optional[threading.Thread] = None

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        self._reconnect_with_backoff()
        self._running = True
        self._cap_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name=f"digit-cap-{self._name}"
        )
        self._cap_thread.start()

    def disconnect(self) -> None:
        self._running = False
        with self._cap_cond:
            self._cap_cond.notify_all()
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=2.0)
            self._cap_thread = None
        if self._digit is not None:
            try:
                self._digit.disconnect()
            except Exception:
                pass
            self._digit = None

    def _get_raw_frame(self) -> Optional[np.ndarray]:
        if self._cap_thread is None:
            raise RuntimeError("DigitSensor not connected. Call connect() first.")
        with self._cap_cond:
            if self._cap_frame is None:
                self._cap_cond.wait(timeout=_CAP_WAIT_TIMEOUT_SEC)
            return self._cap_frame

    def _capture_loop(self) -> None:
        """Drain the camera at full rate; always keep the latest raw frame.

        Owns all fault detection (None frames, a stuck/unchanged stream) and
        reconnect handling itself, since it's the sole reader of self._digit —
        the caller only ever sees the cached frame, never a transient error.
        """
        if self._capture_cpu is not None:
            # Pin this thread to a reserved core: DIGIT's raw stream corrupts
            # (rolls) when capture is scheduled late under machine-wide CPU
            # load. Only effective if the rest of the process is kept OFF
            # that core (set the process affinity to the complement before
            # constructing the sensor, so worker/OMP threads inherit it).
            try:
                os.sched_setaffinity(0, {self._capture_cpu})
                print(f"[{self._name}] Capture thread pinned to CPU {self._capture_cpu}")
            except OSError as e:
                print(f"[{self._name}] Could not pin capture thread to CPU {self._capture_cpu}: {e}")

        none_budget = _FRAME_NONE_BUDGET
        last_fp: Optional[str] = None
        last_change_t = time.monotonic()
        roll_ref: Optional[Tuple[np.ndarray, np.ndarray]] = None
        rolled = 0

        def _reset_fault_state():
            nonlocal none_budget, last_fp, last_change_t, roll_ref, rolled
            none_budget, last_fp, last_change_t = _FRAME_NONE_BUDGET, None, time.monotonic()
            roll_ref, rolled = None, 0

        while self._running:
            try:
                frame = self._digit.get_frame()
            except Exception:
                print(f"[{self._name}] Capture error; attempting reconnect…")
                traceback.print_exc()
                self.disconnect_and_reconnect()
                _reset_fault_state()
                continue

            if frame is None:
                none_budget -= 1
                if none_budget <= 0:
                    print(f"[{self._name}] Too many consecutive None frames; reconnecting…")
                    self.disconnect_and_reconnect()
                    _reset_fault_state()
                continue
            none_budget = _FRAME_NONE_BUDGET

            fp = _fingerprint(frame)
            now = time.monotonic()
            if fp != last_fp:
                last_fp, last_change_t = fp, now
            elif (now - last_change_t) > _STALE_WINDOW_SEC:
                print(f"[{self._name}] Stale frame stream; reconnecting…")
                self.disconnect_and_reconnect()
                _reset_fault_state()
                continue

            if self._detect_roll:
                profiles = _axis_profiles(frame)
                if roll_ref is None:
                    roll_ref = profiles
                else:
                    shift = max((_circular_row_shift(p, r)
                                 for p, r in zip(profiles, roll_ref)), key=abs)
                    if abs(shift) > _ROLL_SHIFT_TOL_ROWS:
                        rolled += 1
                        if rolled >= _ROLL_BUDGET:
                            print(f"[{self._name}] Rolled stream detected "
                                  f"(shift {shift}); reinitializing…")
                            self.disconnect_and_reconnect()
                            _reset_fault_state()
                        # Never publish suspect frames — consumers keep the
                        # last good one until the stream is clean again.
                        continue
                    rolled = 0
                    roll_ref = tuple((1.0 - _ROLL_REF_EMA) * r + _ROLL_REF_EMA * p
                                     for p, r in zip(profiles, roll_ref))

            with self._cap_cond:
                self._cap_frame = frame
                self._cap_cond.notify_all()

    def disconnect_and_reconnect(self) -> None:
        """Tear down and rebuild the DIGIT connection in place.

        Called from the capture thread on stream faults — reuses the same
        Digit/VideoCapture teardown as disconnect(), but without stopping the
        capture loop itself (self._running stays True).
        """
        if self._digit is not None:
            try:
                self._digit.disconnect()
            except Exception:
                pass
            self._digit = None
        self._reconnect_with_backoff()

    def get_serial(self) -> str:
        return self._serial

    def set_intensity_rgb(self, r: int, g: int, b: int) -> None:
        self._intensity_rgb = (r, g, b)
        if self._digit is not None:
            self._digit.set_intensity_rgb(r, g, b)

    # ── internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_device_node(dev) -> None:
        """Create a missing /dev/videoX node inside the container.

        Docker containers have their own /dev tmpfs. Device nodes created on the
        host after container start (e.g. a sensor plugged in later) don't appear
        automatically. The sysfs entry is always present, so we can read the
        major:minor from it and call mknod ourselves. Requires --privileged.
        """
        node = dev.device_node
        if node and not os.path.exists(node):
            dev_attr = dev.attributes.get("dev")
            if dev_attr:
                major, minor = dev_attr.decode().split(":")
                devnum = os.makedev(int(major), int(minor))
                try:
                    os.mknod(node, 0o666 | stat.S_IFCHR, devnum)
                    os.chmod(node, 0o666)
                except PermissionError:
                    # Non-root inside a privileged container — delegate to sudo.
                    subprocess.run(["sudo", "mknod", node, "c", major, minor], check=True)
                    subprocess.run(["sudo", "chmod", "0666", node], check=True)

    def _make_digit(self) -> Digit:
        """Construct a Digit instance by reading sysfs attributes directly.

        Digit(serial) internally calls DigitHandler.find_digit(), which filters on the
        udev property ID_MODEL="DIGIT". That property is only populated by the udev
        daemon — unavailable inside Docker. Sysfs kernel attributes are always present,
        so we locate the device node ourselves and populate Digit without touching
        DigitHandler.
        """
        if self._udev_ctx:
            for dev in self._udev_ctx.list_devices(subsystem="video4linux"):
                parent = dev.find_parent("usb", "usb_device")
                if parent is None:
                    continue
                serial_bytes = parent.attributes.get("serial")
                if not serial_bytes or serial_bytes.decode(errors="replace") != self._serial:
                    continue
                bcd = parent.attributes.get("bcdDevice")
                manufacturer = parent.attributes.get("manufacturer")
                self._ensure_device_node(dev)
                digit = Digit(serial=None)  # skip populate() / DigitHandler lookup
                digit.serial = self._serial
                digit.dev_name = dev.device_node
                digit.manufacturer = manufacturer.decode(errors="replace") if manufacturer else ""
                digit.model = "DIGIT"
                digit.revision = int(bcd.decode(errors="replace").replace(".", "")) if bcd else 0
                return digit
        # pyudev unavailable or device not found via sysfs — fall back to standard lookup
        return Digit(self._serial)

    def _usb_device_present(self) -> bool:
        if not self._udev_ctx:
            return True
        for dev in self._udev_ctx.list_devices(subsystem="video4linux"):
            parent = dev.find_parent("usb", "usb_device")
            if parent is None:
                continue
            serial_bytes = parent.attributes.get("serial")
            if serial_bytes and serial_bytes.decode(errors="replace") == self._serial:
                return True
        return False

    @staticmethod
    def _fourcc_str(cap) -> str:
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip()
        return chars or "?"

    def _request_mjpeg(self) -> None:
        """Ask the driver for MJPEG framing instead of whatever it defaulted to.

        digit_interface never sets CAP_PROP_FOURCC, so the V4L2 backend picks
        its own default — commonly raw YUYV for cheap UVC modules. Raw frames
        have no per-frame resync marker: a USB transfer serviced a moment late
        (e.g. while this process is busy running GPU inference) can shift
        pixel bytes across the frame instead of just dropping it, which shows
        up as the image rolling. MJPEG frames are self-contained (SOI/EOI
        markers), so the same lateness just fails one frame's decode instead
        of corrupting alignment. Best-effort — if the sensor doesn't support
        MJPEG the .set() is a no-op and the format stays whatever it was.
        """
        cap = getattr(self._digit, "_Digit__dev", None)
        if cap is None:
            return
        before = self._fourcc_str(cap)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        after = self._fourcc_str(cap)
        print(f"[{self._name}] Pixel format: {before} -> {after}")

    def _minimize_capture_latency(self) -> None:
        """Discard whatever the driver buffered before we started reading.

        Deliberately does NOT shrink CAP_PROP_BUFFERSIZE to 1: with only one
        V4L2 buffer, the driver's DMA write into the next frame can race a
        concurrent read of that same buffer, tearing the image — it looks
        like the frame rolling rather than a clean stale frame, and gets more
        likely the faster reads happen (exactly what the background capture
        thread does). Leaving the driver's default buffer depth avoids the
        race; the background capture loop reading continuously is what keeps
        get_frame() fresh instead.
        """
        cap = getattr(self._digit, "_Digit__dev", None)
        if cap is None:
            return
        # grab() fetches the next kernel buffer slot without decoding — cheap.
        for _ in range(8):
            cap.grab()

    def _reconnect_with_backoff(self) -> None:
        delay = _RECONNECT_BASE_DELAY
        attempt = 1
        while True:
            try:
                if not self._usb_device_present():
                    print(f"[{self._name}] Waiting for USB device {self._serial} to reappear…")
                    time.sleep(0.5)
                    continue
                self._digit = self._make_digit()
                self._digit.connect()
                if self._fps is not None:
                    # Lower fps halves the isochronous USB traffic — more
                    # timing slack per frame, fewer packet drops under load.
                    self._digit.set_fps(self._fps)
                    print(f"[{self._name}] Stream FPS set to {self._fps}")
                self._request_mjpeg()
                self._minimize_capture_latency()
                if self._intensity_rgb is not None:
                    self._digit.set_intensity_rgb(*self._intensity_rgb)
                print(f"[{self._name}] Connected (attempt {attempt}).")
                return
            except Exception as e:
                print(f"[{self._name}] Connect attempt {attempt} failed: {e}")
                time.sleep(delay)
                delay = min(delay * 1.8, _RECONNECT_MAX_DELAY)
                attempt += 1
