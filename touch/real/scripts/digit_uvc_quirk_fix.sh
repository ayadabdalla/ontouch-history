#!/usr/bin/env bash
# Re-probe DIGIT sensors with uvcvideo quirks disabled — without affecting
# any other UVC device.
#
# Background: this host sets the global uvcvideo `quirks` parameter to
# 0xFFFFFFFF (every quirk force-enabled). That includes STREAM_NO_FID /
# STREAM_NO_EOF, which disable the UVC frame-boundary resync — after a single
# USB packet lost under system load, the DIGIT's raw YUYV stream stays
# byte-shifted ("rolls") until the stream restarts. The DIGIT firmware only
# offers YUYV (no MJPEG), so FID resync is its only recovery mechanism.
#
# uvcvideo reads `quirks` only at device probe time, so this script briefly
# sets it to 0, re-probes just the DIGITs, and restores the previous value:
# the DIGITs get quirks=0; every other UVC device — already connected or
# plugged in later — keeps the global setting.
#
# Run as root, after boot or whenever a DIGIT is replugged. The sensors must
# not be in use. Idempotent.
set -euo pipefail

PARAM=/sys/module/uvcvideo/parameters/quirks
old=$(cat "$PARAM")
trap 'echo "$old" > "$PARAM"' EXIT
echo 0 > "$PARAM"

found=0
for dev in /sys/bus/usb/devices/*; do
    [[ -f "$dev/product" ]] || continue
    [[ "$(cat "$dev/product")" == "DIGIT" ]] || continue
    found=1
    id=$(basename "$dev")
    echo "Re-probing DIGIT $(cat "$dev/serial") at $id ..."
    echo "$id" > /sys/bus/usb/drivers/usb/unbind
    sleep 1
    echo "$id" > /sys/bus/usb/drivers/usb/bind
    sleep 1
done

if [[ $found -eq 0 ]]; then
    echo "No DIGIT devices found on the USB bus." >&2
    exit 1
fi

echo "Done. DIGITs now run with uvcvideo quirks=0 (global value stays $old)."
