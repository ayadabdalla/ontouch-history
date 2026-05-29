# Segmentation Scripts

## run_sam2_offline.py

Runs SAM2 video segmentation offline on a directory of RGB frames or a video file. The user clicks one or more foreground/background points on a chosen prompt frame; SAM2 propagates the segmentation mask through the entire sequence without further interaction.

### Usage

Config is loaded from `perception/segmentation/config/run_sam2_offline.yaml`. Any field can be overridden on the command line with `key=value` syntax.

**Single recording** — set `single_recording` to a directory of RGB frames or a video file; `output` defaults to `<single_recording>/../masks`:

```
python run_sam2_offline.py single_recording=/data/frames
python run_sam2_offline.py single_recording=/data/frames output=/data/masks point=[320,240]
python run_sam2_offline.py single_recording=/data/frames loss_threshold=500 on_loss=skip
```

**Batch** — set `input_base` instead; `input` must be absent (see [Batch mode](#batch-mode)):

```
python run_sam2_offline.py on_loss=skip
python run_sam2_offline.py overwrite=true
```

Left-click foreground / right-click background on the displayed prompt frame. Press Enter (or Space) to confirm with ≥1 click, or `q` to cancel.

### Input

- A directory of RGB image files (JPG/PNG/BMP/TIFF) or a video file (MP4/AVI/MOV/MKV), specified via `cfg.input`.
- One or more (x, y) clicks on the prompt frame: left-click for foreground, right-click for background. A single foreground point can be provided directly in the config (`cfg.point`); otherwise clicks are collected interactively.

### Output

- Binary segmentation masks saved as `<frame_stem>_mask.png` (pixel value 255 = object, 0 = background) in `cfg.output`.
- Per-camera masks are also merged into `segmentation_masks.npy` in the recording root — a `(N,)` object array where each element is a dict keyed by camera name (`"orbbec"`, `"rs_D435"`, `"rs_D405"`).
- Optional colour-overlay images written to `cfg.output/overlays/` when `cfg.save_overlays` is true.

### Loss recovery

When the tracked object is lost (mask area at or below `loss_threshold` pixels), the behaviour depends on `on_loss`:

| `on_loss` | Behaviour |
|-----------|-----------|
| `interactive` *(default)* | The first lost frame is displayed. The user clicks a new foreground point to re-initialize tracking, presses `S` to skip the frame with an empty mask, or `Q` to stop and save what has been accumulated so far. SAM2 is re-run with all prompts accumulated to that point. Repeats until no lost frames remain or the user stops. |
| `skip` | Lost frames are filled with empty masks automatically and processing continues. No user interaction required. |
| `stop` | Processing stops at the first lost frame. All remaining frames are saved as empty masks. No user interaction required. |

### Batch mode

The script discovers recordings automatically under `cfg.input_base` using the layout:

```
{input_base}/{type}/{type}_{n}/extracted_recording_{ts}/{camera.dir}
```

Each (object-type, instance, recording, camera) combination where the input directory exists and has not already been processed is queued as a run. Already-processed runs (output directory with `*_mask.png` files present) are skipped unless `overwrite=true` is passed:

```
python run_sam2_offline.py overwrite=true
```

---

## run_sam3_offline.py

Offline SAM3 segmentation. See `sam3.py` (`SAM3Segmentator`) for the streaming interface used in pipelines.

