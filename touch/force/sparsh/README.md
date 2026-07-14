# Sparsh force estimation on live DIGIT sensors

Running Sparsh inference (plus a cv2 GUI) in the same process — or even on the
same CPU cores — as DIGIT frame capture corrupts the tactile stream. This
README documents the working online setup: **ZMQ process separation + CPU
pinning with `taskset`**.

## The problem

Under CPU load, DIGIT frames start "rolling" (the image scrolls by whole
lines). This is not data mangling — it is stream slippage in the kernel:

- The xhci (USB 3) interrupt on the lab machine is effectively serviced on
  **CPU 2 only** (check `/proc/irq/<irq>/effective_affinity_list`).
- Any heavy load on that core makes the kernel miss URB resubmissions
  (`Failed to resubmit video URB` in dmesg), punching ~32 KB line-aligned
  holes into the raw YUYV stream.
- With the host's `uvcvideo quirks=0xFFFFFFFF` (forces `STREAM_NO_FID`),
  frame slicing never re-anchors, so the slip accumulates and the image
  scrolls.

No userspace arrangement *inside* one process can fix this: in-process
capture shares the GIL with Sparsh inference, so capture stalls no matter
what thread affinity is used. The fix has two parts, both required:

1. **Process boundary** — capture runs in dedicated `digit_zmq_server.py`
   processes; the Sparsh consumer subscribes over ZMQ.
2. **CPU affinity** — the heavy Sparsh/GUI process is kept off the xhci IRQ
   core so the kernel can always service USB interrupts.

## The recipe (24-core lab machine, xhci IRQ on CPU 2)

Start one ZMQ server per sensor, pinned to the reserved low cores but
**excluding CPU 2**, which stays free for IRQ servicing:

```bash
taskset -c 0,1,3 python touch/real/scripts/digit_zmq_server.py --serial D20866 --port 9100
taskset -c 0,1,3 python touch/real/scripts/digit_zmq_server.py --serial D20955 --port 9200
```

(Each server publishes JPEG frames on `--port` and answers control requests
on `--port + 1`.)

Then run the Sparsh consumer pinned to the remaining cores:

```bash
taskset -c 4-23 python touch/force/sparsh/scripts/stream_normal_force.py \
    --zmq localhost:9100 localhost:9200
```

`taskset -c 4-23` confines Sparsh inference, torch worker threads, and the
cv2 display to cores 4–23. Cores 0–3 are reserved: CPU 2 for the xhci
interrupt, the rest for the lightweight capture servers. With this split the
DIGIT stream stays clean indefinitely, regardless of inference/GUI load.

The same pattern applies to the controller entry points
(`run_dual_sensor.py`) — anything that consumes frames and does heavy work
should run under `taskset -c 4-23` against ZMQ servers, never with
in-process USB capture.

## Adapting to another machine

The core numbers are machine-specific. To port the recipe:

1. Find the xhci IRQ: `grep xhci /proc/interrupts`.
2. Find where it is actually serviced:
   `cat /proc/irq/<irq>/effective_affinity_list`.
3. Reserve that core (and a couple of neighbours for the capture servers);
   pin every heavy process to the remaining cores.

Alternatively, move the IRQ itself
(`echo <core> | sudo tee /proc/irq/<irq>/smp_affinity_list`) — but beware
`irqbalance` undoing it.

## Safety nets

- `DigitSensor(detect_roll=True)` ([touch/real/digit.py](../../real/digit.py))
  detects accumulated line shifts and auto-reinitializes the stream.
- [touch/real/scripts/digit_uvc_quirk_fix.sh](../../real/scripts/digit_uvc_quirk_fix.sh)
  re-probes the DIGITs with `quirks=0`, removing the `STREAM_NO_FID` behavior
  that prevents re-anchoring.
- Do **not** raise process RT priority to ≥ 50 as a "fix": on the PREEMPT_RT
  kernel this collides with the kernel's threaded IRQ handlers (FIFO 50) and
  can hang the machine.
