# OnTouch Datasets

Each dataset defines its own filesystem contract below. Discovery is decoupled from the dataset via `DiscoveryProtocol` / `RecordingPaths` — see `touch/dataset/discovery.py`. A concrete collection source for dataset loaders is the interactive controller; see [collection/README.md](../../collection/README.md) for its full data contract.

To generate data that conforms to these contracts from the interactive controller example, see [d2t_data_preparation.md](d2t_data_preparation.md).

---

## 1. D2T Dataset

`D2TDataset` pairs **rendered virtual depth patches** (x input) with
**DIGIT tactile images** (y target) for training the D2T model.

The data loader is agnostic to how the raw data was collected. Any `DiscoveryProtocol`
that returns `RecordingPaths` with `digit_right_dir`, `digit_left_dir`, and
`contact_depth_patches_dir` populated is a valid source.

### Minimum required layout

Each `RecordingPaths` returned by discovery must point to:

```
<root>/
├── digit_right_frames/     00000.png … 0000N.png   RIGHT DIGIT, BGR uint8, one per recording frame
├── digit_left_frames/      00000.png … 0000N.png   LEFT  DIGIT, BGR uint8, one per recording frame
└── contact_depth_patches/
    ├── *cam_left*_*_depth.png     16-bit PNG, values in mm, one per rendered frame
    ├── *cam_right*_*_depth.png    16-bit PNG, values in mm, one per rendered frame
    └── contact_depth_patches_index.npz      must contain recording_frame_idx [M] (see below)
```

Everything else in the folder is ignored by the data loader.

### Index spaces

Two independent frame counters exist per recording:

**Recording frame index** (0 … F-1) — the original captured frame number.
`digit_right_frames/` and `digit_left_frames/` are indexed by this counter.

**Render frame index** (0 … M-1) — sequential index over *saved* depth patches.
M ≤ F because frames with no valid pose are skipped during rendering.

`contact_depth_patches_index.npz` must supply `recording_frame_idx[i]` so the data loader can look up
the DIGIT image that corresponds to render frame `i`.

### Camera / sensor side mapping

| folder | physical side | paired depth glob |
|--------|--------------|-------------------|
| `digit_right_frames/` | RIGHT finger | `*cam_right*_*_depth.png` |
| `digit_left_frames/`  | LEFT  finger | `*cam_left*_*_depth.png`  |
