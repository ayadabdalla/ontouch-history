from __future__ import annotations
import hashlib
import json
import os
from collections import deque
from glob import glob
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple
from PIL import Image
import imageio.v3 as iio
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from touch.force.sparsh.digit_inputs_builder import get_resize_transform, load_sample

from .discovery import D2TRecordingPaths, DiscoveryProtocol, discover_interactive_controller


# Contact detection constants, mirroring stream_normal_force.py: std-dev of the mean
# over a rolling window of background-subtracted frames, above which the sensor counts
# as touching.
CONTACT_THRESHOLD = 0.017
CONTACT_WINDOW = 5

# Fill value the renderer leaves where no geometry is in view. The patch cameras sit
# centimetres from the gel, so an exact 1.000 m reading is the sentinel, never a
# real surface. Far-plane fills (e.g. 50082 mm) are caught by `far_clip_m` instead.
DEPTH_SENTINEL_MM = 1000


def read_depth_png(
    path: str,
    far_clip_m: float = 10.0,
    sentinel_mm: Optional[int] = DEPTH_SENTINEL_MM,
) -> np.ndarray:
    """Read 16-bit PNG depth in mm; return float32 in metres with NaN for invalid pixels.

    Invalid means zero, at/beyond ``far_clip_m``, or equal to ``sentinel_mm``
    (pass ``None`` to keep sentinel pixels).
    """
    depth_mm = iio.imread(path).astype(np.uint16)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    invalid = (depth_mm == 0) | (depth_m >= far_clip_m)
    if sentinel_mm is not None:
        invalid |= depth_mm == np.uint16(sentinel_mm)
    depth_m[invalid] = np.nan
    return depth_m


def depth_patch_is_empty(
    path: str,
    far_clip_m: float = 10.0,
    sentinel_mm: Optional[int] = DEPTH_SENTINEL_MM,
) -> bool:
    """True when a rendered patch has no valid pixel left — all NaN/zero/sentinel.

    Such a patch normalizes to a uniformly black image, which is an input the model
    cannot learn anything from and a target-free pair that only dilutes the loss.
    """
    return not bool(np.isfinite(read_depth_png(path, far_clip_m, sentinel_mm)).any())


def list_depth_files(folder: str, cam_tag: str) -> List[str]:
    return sorted(glob(os.path.join(folder, f"*{cam_tag}*_*_depth.png")),
                  key=lambda p: os.path.basename(p))


def _normalize_depth_01(d: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Per-frame normalization over valid pixels (1–99th percentiles). Returns (H,W) float32 in [0,1]."""
    valid = np.isfinite(d)
    if valid.sum() == 0:
        H, W = d.shape
        return np.zeros((H, W), np.float32), 0.0, 1.0
    vals = d[valid]
    lo, hi = np.percentile(vals, [1, 99]).astype(np.float32)
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((d - lo) / (hi - lo), 0, 1).astype(np.float32)
    norm[~valid] = 0.0
    return norm, float(lo), float(hi)


def _depth_to_turbo_rgb(norm01: np.ndarray) -> np.ndarray:
    """Map [0,1] grayscale to Turbo colormap (uint8 RGB). Input (H,W) -> output (H,W,3)."""
    import cv2
    img8 = (norm01 * 255.0).round().astype(np.uint8)
    bgr = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _rotate_180_np(img: np.ndarray) -> np.ndarray:
    # Physical DIGIT sensors are mounted upside-down: full 180° rotation.
    return np.ascontiguousarray(np.rot90(img, 2))


def digit_contact_scores(
    digit_paths: List[str],
    bg_frame: int = 3,
    window: int = CONTACT_WINDOW,
    img_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Per-frame contact score read off the DIGIT signal itself — no threshold.

    Offline port of the streaming detector in
    ``touch/force/sparsh/scripts/stream_normal_force.py``: each frame is background-
    subtracted, resized to the Sparsh input size, blurred and pushed into a rolling
    window; the std-dev of the window mean rises once the gel deforms. Returns that
    std-dev per frame, aligned with ``digit_paths``.

    Split out from :func:`digit_contact_flags` because the score is the expensive
    part (a full decode + resize of every frame) and does not depend on the
    threshold at all. Anything sweeping the threshold — the extrinsics calibration
    in ``touch/dataset/scripts/calibrate_extrinsics_from_first_contact.py`` — can
    compute the score once and compare it against as many thresholds as it likes.

    ``bg_frame`` is 1-based (same convention as D2TDataset.bg_frame). The window
    starts empty rather than primed with no-contact frames — recordings begin
    untouched, so the first frames score low either way.
    """
    import cv2

    scores = np.zeros(len(digit_paths), dtype=np.float32)
    if not digit_paths:
        return scores

    resize = get_resize_transform(img_size)
    bg_idx = min(max(int(bg_frame) - 1, 0), len(digit_paths) - 1)
    bg = np.asarray(Image.open(digit_paths[bg_idx]).convert("RGB"))

    buf: deque = deque(maxlen=int(window))
    for k, p in enumerate(digit_paths):
        img = np.asarray(Image.open(p).convert("RGB"))
        fg = resize(load_sample(img, bg)).permute(1, 2, 0).numpy()
        fg = cv2.GaussianBlur(fg, (5, 5), 0)
        buf.append(fg)
        scores[k] = float(np.mean(np.array(buf), axis=0).std())
    return scores


def digit_contact_flags(
    digit_paths: List[str],
    bg_frame: int = 3,
    threshold: float = CONTACT_THRESHOLD,
    window: int = CONTACT_WINDOW,
    img_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Per-frame contact flags: :func:`digit_contact_scores` above ``threshold``."""
    return digit_contact_scores(digit_paths, bg_frame, window, img_size) > threshold


DIGIT_DIR_PATTERN = "digit_{side}_frames"


def digit_contact_scores_cached(
    recording_dir: str,
    side: str,
    bg_frame: int = 3,
    window: int = CONTACT_WINDOW,
    cache_dir: Optional[str] = None,
    digit_dir_pattern: str = DIGIT_DIR_PATTERN,
) -> np.ndarray:
    """:func:`digit_contact_scores` for one side of an extracted recording, memoised.

    Decoding and background-subtracting a ~700-frame DIGIT stream costs tens of
    seconds, and several consumers want the same numbers: the extrinsics
    calibration sweeps thresholds against them, and the offline pose trackers gate
    their rotation constraint on them. The score is threshold-free, so the cache is
    too — every consumer and every threshold shares one pass over the frames.

    The key covers every parameter that changes the answer plus the frame count, so
    a re-extracted recording invalidates itself. Returns an empty array when the
    recording carries no frames for that side.
    """
    paths = sorted(glob(os.path.join(recording_dir, digit_dir_pattern.format(side=side), "*")))
    if not paths:
        return np.zeros(0, dtype=np.float32)

    cache_file = None
    if cache_dir:
        key = json.dumps(
            {
                "dir": os.path.abspath(recording_dir),
                "side": side,
                "n": len(paths),
                "window": int(window),
                "bg_frame": int(bg_frame),
            },
            sort_keys=True,
        )
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest() + ".npy")
        if os.path.isfile(cache_file):
            return np.load(cache_file)

    scores = digit_contact_scores(paths, bg_frame=int(bg_frame), window=int(window))
    if cache_file:
        np.save(cache_file, scores)
    return scores


def combine_contact_sides(left: np.ndarray, right: np.ndarray, require: str) -> np.ndarray:
    """Reduce the two per-side contact flag streams to one, truncated to the shorter."""
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    if require == "both":
        return left & right
    if require == "either":
        return left | right
    if require == "left":
        return left
    if require == "right":
        return right
    raise ValueError(f"contact require must be both|either|left|right, got {require!r}")


def first_contact_index(flags: np.ndarray, min_run: int) -> Optional[int]:
    """First frame that begins ``min_run`` sustained contact frames.

    ``min_run`` rejects a single-frame blip — the detector is a std-dev over a
    rolling window and one bumped cable spikes it. A real grasp holds.
    """
    run = max(int(min_run), 1)
    for i in range(len(flags) - run + 1):
        if flags[i : i + run].all():
            return i
    return None


class D2TDataset(Dataset):
    """
    Dataset producing (depth_patch, digit_image) pairs filtered to contact frames.

    Contact is detected from the DIGIT signal (see `digit_contact_flags`), not from
    the rendered depth patch distance. Contact frames whose depth patch carries no
    geometry at all (all NaN/zero/sentinel) are dropped on top of that — see
    `depth_patch_is_empty` and `drop_empty_depth`.

    Each item:
        x: Tensor [C,H,W] — normalized depth (C=1 grayscale or C=3 Turbo RGB).
        y: Tensor [3,H,W] — Digit RGB in [0,1], optionally background-subtracted.
        meta: dict with side, frame_idx, lo, hi, depth_path, digit_path, recording_frame_idx, fitness, …

    By default yields samples for both sides only at frames where both are in contact.
    Set side='left'/'right' to restrict; require_both_contact=False for per-side filtering.
    """

    def __init__(
        self,
        source: str | Sequence[str],
        discovery: DiscoveryProtocol[D2TRecordingPaths] = discover_interactive_controller,
        contact_threshold: float = CONTACT_THRESHOLD,
        contact_window: int = CONTACT_WINDOW,
        far_clip_m: float = 10.0,
        depth_sentinel_mm: Optional[int] = DEPTH_SENTINEL_MM,
        drop_empty_depth: bool = True,
        side: Literal["left", "right", "both"] = "both",
        require_both_contact: bool = True,
        subtract_background: bool = True,
        bg_frame: int = 3,
        rotate_180: bool = True,
        use_colormap: bool = False,
        resize_to: Optional[Tuple[int, int]] = None,
        input_transform: Optional[T.Compose] = None,
        target_transform: Optional[T.Compose] = None,
    ):
        super().__init__()

        recordings = discovery(source)

        self.contact_threshold = float(contact_threshold)
        self.contact_window = int(contact_window)
        self.far_clip_m = float(far_clip_m)
        self.depth_sentinel_mm = None if depth_sentinel_mm is None else int(depth_sentinel_mm)
        self.drop_empty_depth = bool(drop_empty_depth)
        self.side = side
        self.require_both_contact = bool(require_both_contact)
        self.rotate_180 = bool(rotate_180)
        self.use_colormap = bool(use_colormap)
        self.resize_to = resize_to
        self.subtract_background = subtract_background
        self.bg_frame = int(bg_frame)
        self.input_transform = input_transform or T.ToTensor()
        self.target_transform = target_transform or T.ToTensor()

        self.left_depth_paths_all: List[str] = []
        self.right_depth_paths_all: List[str] = []
        self.digit_left_paths_all: List[str] = []
        self.digit_right_paths_all: List[str] = []
        self.samples: List[Tuple] = []
        self.manifests: List[dict] = []
        self.manifest_paths: List[str] = []
        self.recording_sizes: Dict[str, dict] = {}
        self._digit_offsets: Dict[str, Tuple[int, int]] = {}

        for rec in recordings:
            print(f"[dataset] found recording: {rec.root}")

            if rec.contact_depth_patches_dir is None:
                print(f"[dataset] no contact_depth_patches dir; skipping {rec.root}")
                continue

            manifest_path = Path(rec.contact_depth_patches_dir) / "contact_depth_patches_index.npz"
            manifest = None
            if manifest_path.exists():
                self.manifest_paths.append(str(manifest_path))
                manifest = {k: v[...] for k, v in np.load(manifest_path, allow_pickle=True).items()}
                self.manifests.append(manifest)
                print(f"[dataset] loaded manifest from {manifest_path}")
            else:
                print(f"[dataset] no manifest at {manifest_path}")

            left_depth_paths = list_depth_files(rec.contact_depth_patches_dir, "cam_left")
            right_depth_paths = list_depth_files(rec.contact_depth_patches_dir, "cam_right")
            digit_left_paths = sorted(glob(os.path.join(rec.digit_left_dir, "*")))
            digit_right_paths = sorted(glob(os.path.join(rec.digit_right_dir, "*")))

            n_left = len(left_depth_paths)
            n_right = len(right_depth_paths)
            n_digit_left = len(digit_left_paths)
            n_digit_right = len(digit_right_paths)

            # Contact comes from the DIGIT frames, so it is indexed by recording frame;
            # depth-patch index i maps there through the manifest.
            left_contact = digit_contact_flags(
                digit_left_paths, self.bg_frame, self.contact_threshold, self.contact_window
            )
            right_contact = digit_contact_flags(
                digit_right_paths, self.bg_frame, self.contact_threshold, self.contact_window
            )

            valid_frames: List[Tuple[int, int, bool, bool]] = []   # (patch_idx, rec_idx, left, right)
            for i in range(max(n_left, n_right)):
                recording_frame_idx = int(manifest['recording_frame_idx'][i]) if (
                    manifest is not None
                    and 'recording_frame_idx' in manifest
                    and i < len(manifest['recording_frame_idx'])
                ) else i
                if recording_frame_idx < 0:
                    continue
                left_ok = recording_frame_idx < len(left_contact) and bool(left_contact[recording_frame_idx])
                right_ok = recording_frame_idx < len(right_contact) and bool(right_contact[recording_frame_idx])
                keep = (left_ok and right_ok) if self.require_both_contact else (left_ok or right_ok)
                if keep:
                    valid_frames.append((i, recording_frame_idx, left_ok, right_ok))

            left_offset = len(self.left_depth_paths_all)
            right_offset = len(self.right_depth_paths_all)
            digit_left_offset = len(self.digit_left_paths_all)
            digit_right_offset = len(self.digit_right_paths_all)
            self._digit_offsets[rec.root] = (digit_left_offset, digit_right_offset)

            self.left_depth_paths_all.extend(left_depth_paths)
            self.right_depth_paths_all.extend(right_depth_paths)
            self.digit_left_paths_all.extend(digit_left_paths)
            self.digit_right_paths_all.extend(digit_right_paths)

            left_count = right_count = 0
            empty_depth = 0
            for i, recording_frame_idx, left_ok, right_ok in valid_frames:
                if self.side in ("left", "both") and left_ok and i < n_left and recording_frame_idx < n_digit_left:
                    if self._is_empty_depth(left_depth_paths[i]):
                        empty_depth += 1
                    else:
                        self.samples.append(("left", left_offset + i, i, rec, manifest, digit_left_offset + recording_frame_idx))
                        left_count += 1
                if self.side in ("right", "both") and right_ok and i < n_right and recording_frame_idx < n_digit_right:
                    if self._is_empty_depth(right_depth_paths[i]):
                        empty_depth += 1
                    else:
                        self.samples.append(("right", right_offset + i, i, rec, manifest, digit_right_offset + recording_frame_idx))
                        right_count += 1

            if empty_depth:
                print(f"[dataset] dropped {empty_depth} contact frames with empty depth patches "
                      f"(all NaN/zero/{self.depth_sentinel_mm}mm sentinel)")

            self.recording_sizes[rec.root] = {
                "left": left_count,
                "right": right_count,
                "sum": left_count + right_count,
            }

        if not self.samples:
            raise RuntimeError(
                "No samples after contact + empty-depth filtering across all recordings. "
                f"Check folders and thresholds (contact_threshold={self.contact_threshold}, "
                f"contact_window={self.contact_window}, "
                f"require_both_contact={self.require_both_contact}, "
                f"drop_empty_depth={self.drop_empty_depth}, far_clip_m={self.far_clip_m})."
            )

        print(f"[dataset] total samples: {len(self.samples)}")

    def _is_empty_depth(self, depth_path: str) -> bool:
        """Whether this patch should be dropped for carrying no geometry."""
        return self.drop_empty_depth and depth_patch_is_empty(
            depth_path, self.far_clip_m, self.depth_sentinel_mm
        )

    def get_original_nth_bg_by_side(self, nth: int = 3, recording: Optional[D2TRecordingPaths] = None) -> dict:
        """Load the Nth (1-based) Digit frame per side from the given recording, bypassing contact filtering."""
        if recording is None:
            return {}

        left_offset, right_offset = self._digit_offsets.get(recording.root, (0, 0))
        bg = {}

        def _load(path: str) -> torch.Tensor:
            img = Image.open(path).convert("RGB")
            if self.resize_to is not None:
                W, H = self.resize_to
                img = img.resize((W, H), Image.BILINEAR)
            return self.target_transform(img).detach().cpu()

        global_left = left_offset + nth - 1
        if 0 <= global_left < len(self.digit_left_paths_all):
            bg[("left",)] = _load(self.digit_left_paths_all[global_left])

        global_right = right_offset + nth - 1
        if 0 <= global_right < len(self.digit_right_paths_all):
            bg[("right",)] = _load(self.digit_right_paths_all[global_right])

        return bg

    def subtract_background_rgb(self, y: torch.Tensor, y_bg: Optional[torch.Tensor]) -> torch.Tensor:
        """Background-subtract Digit RGB: returns abs-diff in [0,1], shape [3,H,W]."""
        if y_bg is None:
            return y
        import cv2
        if y.shape[-2:] != y_bg.shape[-2:]:
            y_bg = torch.from_numpy(
                cv2.resize(y_bg.permute(1, 2, 0).numpy(), (y.shape[2], y.shape[1]), interpolation=cv2.INTER_LINEAR)
            ).permute(2, 0, 1)
        diff = (y - y_bg.to(y.device, dtype=y.dtype)).abs()
        m = diff.max()
        return (diff / m) if float(m) > 0 else diff

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        side, i, index_in_set, rec, manifest, digit_global_idx = self.samples[idx]

        if side == "left":
            depth_path = self.left_depth_paths_all[i]
            digit_path = self.digit_left_paths_all[digit_global_idx]
        else:
            depth_path = self.right_depth_paths_all[i]
            digit_path = self.digit_right_paths_all[digit_global_idx]

        d_m = read_depth_png(depth_path, far_clip_m=self.far_clip_m, sentinel_mm=self.depth_sentinel_mm)
        norm01, lo, hi = _normalize_depth_01(d_m)

        if self.rotate_180:
            norm01 = _rotate_180_np(norm01)

        if self.use_colormap:
            depth_img = Image.fromarray(_depth_to_turbo_rgb(norm01), mode="RGB")
        else:
            depth_img = Image.fromarray((norm01 * 255.0).round().astype(np.uint8), mode="L")

        digit_img = Image.open(digit_path).convert("RGB")

        if self.resize_to is not None:
            W, H = self.resize_to
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            digit_img = digit_img.resize((W, H), Image.BILINEAR)

        x = self.input_transform(depth_img)
        y = self.target_transform(digit_img)

        y_bg = self.get_original_nth_bg_by_side(nth=self.bg_frame, recording=rec).get((side,), None)
        if self.subtract_background:
            y = self.subtract_background_rgb(y, y_bg)

        meta: Dict[str, object] = dict(
            side=side,
            frame_idx=index_in_set,
            lo=lo,
            hi=hi,
            depth_path=depth_path,
            digit_path=digit_path,
            background=y_bg,
            set_path=rec.root,
            dataset_idx=idx,
        )
        if manifest is not None:
            set_index = next(
                (mi for mi, mpath in enumerate(self.manifest_paths) if rec.root in mpath), 0
            )
            meta['set_index'] = set_index
            try:
                if 'recording_frame_idx' in manifest and index_in_set < len(manifest['recording_frame_idx']):
                    meta['recording_frame_idx'] = int(manifest['recording_frame_idx'][index_in_set])
                    meta['frame_idx'] = meta['recording_frame_idx']
                if 'fitness' in manifest and index_in_set < len(manifest['fitness']):
                    meta['fitness'] = float(manifest['fitness'][index_in_set])
                if 'icp_rmse' in manifest and index_in_set < len(manifest['icp_rmse']):
                    meta['icp_rmse'] = float(manifest['icp_rmse'][index_in_set])
                if 'pose_source' in manifest and index_in_set < len(manifest['pose_source']):
                    meta['pose_source'] = str(manifest['pose_source'][index_in_set])
            except (IndexError, KeyError, ValueError):
                pass

        return x, y, meta


if __name__ == "__main__":
    import cv2
    base = "/home/opid30up/ontouch/data/recordings"
    ds = D2TDataset(
        source=base,
        far_clip_m=10.0,
        side="both",
        require_both_contact=True,
        rotate_180=True,
        use_colormap=False,
        resize_to=(256, 256),
    )
    print("len:", len(ds))
    cv2.namedWindow("x (input) | y (target)", cv2.WINDOW_NORMAL)
    for idx in range(len(ds)):
        x, y, meta = ds[idx]
        print(f"Sample {idx}: x={tuple(x.shape)} y={tuple(y.shape)} meta={meta}")
        x_np = x[0].cpu().numpy() if x.shape[0] == 1 else x.permute(1, 2, 0).cpu().numpy()
        y_np = y.permute(1, 2, 0).cpu().numpy()
        x_bgr = cv2.cvtColor((x_np * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) if x.shape[0] == 1 else (x_np * 255).astype(np.uint8)
        combined = np.hstack((x_bgr, (y_np * 255).astype(np.uint8)))
        cv2.imshow("x (input) | y (target)", combined)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
