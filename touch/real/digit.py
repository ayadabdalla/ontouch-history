from __future__ import annotations

import hashlib
import os
import stat
import subprocess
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
    """

    def __init__(
        self,
        serial: str,
        name: Optional[str] = None,
        preprocessing: Optional[PreprocessingInterface] = None,
        intensity_rgb: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__(preprocessing=preprocessing)
        self._serial = serial
        self._name = name or serial
        self._digit: Optional[Digit] = None
        self._last_fp: Optional[str] = None
        self._last_change_t: float = 0.0
        self._none_budget: int = _FRAME_NONE_BUDGET
        self._intensity_rgb: Optional[Tuple[int, int, int]] = intensity_rgb
        self._udev_ctx = None
        if _HAS_PYUDEV:
            try:
                self._udev_ctx = pyudev.Context()
            except Exception:
                pass

    # ── TactileSensorInterface ────────────────────────────────────────────────

    def connect(self) -> None:
        self._reconnect_with_backoff()

    def disconnect(self) -> None:
        if self._digit is not None:
            try:
                self._digit.disconnect()
            except Exception:
                pass
            self._digit = None

    def _get_raw_frame(self) -> Optional[np.ndarray]:
        if self._digit is None:
            raise RuntimeError("DigitSensor not connected. Call connect() first.")

        try:
            frame = self._digit.get_frame()
            if frame is None:
                self._none_budget -= 1
                if self._none_budget <= 0:
                    raise RuntimeError("Too many consecutive None frames")
                return None
            self._none_budget = _FRAME_NONE_BUDGET

            fp = _fingerprint(frame)
            now = time.monotonic()
            if fp != self._last_fp:
                self._last_fp = fp
                self._last_change_t = now
            elif (now - self._last_change_t) > _STALE_WINDOW_SEC:
                raise RuntimeError("Stale frame stream (unchanged for window)")
            return frame

        except Exception:
            print(f"[{self._name}] Stream error; attempting reconnect…")
            traceback.print_exc()
            self.disconnect()
            self._reconnect_with_backoff()
            try:
                frame = self._digit.get_frame()
                if frame is not None:
                    self._last_fp = _fingerprint(frame)
                    self._last_change_t = time.monotonic()
                    self._none_budget = _FRAME_NONE_BUDGET
                return frame
            except Exception:
                traceback.print_exc()
                return None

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

    def _minimize_capture_latency(self) -> None:
        """Minimize V4L2 buffer latency so get_frame() returns the freshest frame.

        Two-pronged approach:
        1. Try to shrink the V4L2 buffer to 1 frame via CAP_PROP_BUFFERSIZE — best
           effort, V4L2 often ignores this when set after open().
        2. Unconditionally drain whatever is currently buffered by grabbing and
           discarding up to 8 frames — eliminates any stale frames accumulated
           since the device was opened, regardless of whether (1) worked.
        """
        cap = getattr(self._digit, "_Digit__dev", None)
        if cap is None:
            return
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        # Drain stale frames regardless of whether the buffer-size set worked.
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
                self._minimize_capture_latency()
                if self._intensity_rgb is not None:
                    self._digit.set_intensity_rgb(*self._intensity_rgb)
                self._last_fp = None
                self._last_change_t = time.monotonic()
                self._none_budget = _FRAME_NONE_BUDGET
                print(f"[{self._name}] Connected (attempt {attempt}).")
                return
            except Exception as e:
                print(f"[{self._name}] Connect attempt {attempt} failed: {e}")
                time.sleep(delay)
                delay = min(delay * 1.8, _RECONNECT_MAX_DELAY)
                attempt += 1
