"""One-time seeded draw of the frozen D2T instance split.

Counts contact samples per instance (same filtering as D2TDataset defaults),
applies the eligibility rule, draws one val and one test instance per type
uniformly at random, and writes the frozen split YAML.

Run once, commit the output, then never re-run against the same collection:
the split file — not this script — is the artifact of record. Refuses to
overwrite an existing split file unless --force is given.

Usage:
    python draw_d2t_split.py [--source /d2t_data/fruits] [--seed 0]
                             [--min-samples 40] [--out .../d2t_split_fruits.yaml]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict
from datetime import date
from glob import glob

from omegaconf import OmegaConf

import numpy as np

from touch.dataset.discovery import discover_interactive_controller
from touch.dataset.d2t_dataset import (
    CONTACT_THRESHOLD, CONTACT_WINDOW, digit_contact_flags, list_depth_files,
)
from touch.dataset.splits import instance_of, type_of

DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../cfg/d2t_split_fruits.yaml"
)


def count_samples(rec, contact_threshold: float, contact_window: int, bg_frame: int = 3) -> int:
    """Both-contact dataset samples for one recording (frames in contact on both sides × 2)."""
    if rec.contact_depth_patches_dir is None:
        return 0
    n_patches = min(
        len(list_depth_files(rec.contact_depth_patches_dir, "cam_left")),
        len(list_depth_files(rec.contact_depth_patches_dir, "cam_right")),
    )
    left = digit_contact_flags(
        sorted(glob(os.path.join(rec.digit_left_dir, "*"))), bg_frame, contact_threshold, contact_window
    )
    right = digit_contact_flags(
        sorted(glob(os.path.join(rec.digit_right_dir, "*"))), bg_frame, contact_threshold, contact_window
    )

    # Depth-patch index → recording (digit) frame index, same mapping D2TDataset uses.
    manifest_path = os.path.join(rec.contact_depth_patches_dir, "contact_depth_patches_index.npz")
    if os.path.exists(manifest_path):
        with np.load(manifest_path, allow_pickle=True) as m:
            rec_idxs = m["recording_frame_idx"][:n_patches] if "recording_frame_idx" in m else np.arange(n_patches)
    else:
        rec_idxs = np.arange(n_patches)

    n = sum(
        1 for i in rec_idxs
        if 0 <= i < len(left) and 0 <= i < len(right) and left[i] and right[i]
    )
    return 2 * n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="/d2t_data/fruits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-samples", type=int, default=40,
                    help="instance eligibility threshold (both-contact samples)")
    ap.add_argument("--contact-threshold", type=float, default=CONTACT_THRESHOLD,
                    help="DIGIT-signal std-dev above which a frame counts as contact")
    ap.add_argument("--contact-window", type=int, default=CONTACT_WINDOW,
                    help="rolling window length for the contact detector")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing split file")
    args = ap.parse_args()

    out_path = os.path.abspath(args.out)
    if os.path.exists(out_path) and not args.force:
        sys.exit(f"Refusing to overwrite existing split file: {out_path} (use --force)")

    # Count samples per instance, grouped by type.
    counts_by_type: dict = defaultdict(dict)
    for rec in discover_interactive_controller(args.source):
        n = count_samples(rec, args.contact_threshold, args.contact_window)
        counts_by_type[type_of(rec)][instance_of(rec)] = (
            counts_by_type[type_of(rec)].get(instance_of(rec), 0) + n
        )

    rule = (
        f"instance eligible if >= {args.min_samples} both-contact samples "
        f"(digit contact_threshold={args.contact_threshold}); types with >= 2 eligible instances "
        f"get 1 val + 1 test instance drawn uniformly at random; "
        f"all remaining instances are train"
    )

    rng = random.Random(args.seed)
    splits = {"train": {}, "val": {}, "test": {}}
    counts_flat = {}
    for typ in sorted(counts_by_type):
        counts = counts_by_type[typ]
        counts_flat.update(counts)
        eligible = sorted(i for i, n in counts.items() if n >= args.min_samples)
        if len(eligible) >= 2:
            drawn = rng.sample(eligible, 2)
            splits["val"][typ] = [drawn[0]]
            splits["test"][typ] = [drawn[1]]
            held = set(drawn)
        else:
            held = set()
            print(f"[draw] type '{typ}': {len(eligible)} eligible instance(s) — all instances go to train")
        splits["train"][typ] = sorted(i for i in counts if i not in held)

    split_doc = {
        "meta": {
            "source": os.path.abspath(args.source),
            "seed": args.seed,
            "drawn": str(date.today()),
            "rule": rule,
            "counts_at_draw": dict(sorted(counts_flat.items())),
        },
        "splits": splits,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    OmegaConf.save(OmegaConf.create(split_doc), out_path)

    print(f"\n[draw] seed={args.seed}  rule: {rule}")
    for role in ("val", "test"):
        picks = {t: v[0] for t, v in splits[role].items()}
        total = sum(counts_flat[i] for i in picks.values())
        print(f"[draw] {role:5}: {picks}  ({total} samples)")
    print(f"[draw] wrote {out_path}")


if __name__ == "__main__":
    main()
