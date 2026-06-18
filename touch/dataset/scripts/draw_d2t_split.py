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

from omegaconf import OmegaConf

from touch.dataset.discovery import discover_interactive_controller
from touch.dataset.d2t_dataset import list_depth_files, _contact_indices
from touch.dataset.splits import instance_of, type_of

DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../cfg/d2t_split_fruits.yaml"
)


def count_samples(rec, contact_max_m: float, far_clip_m: float) -> int:
    """Both-contact dataset samples for one recording (frames in contact on both sides × 2)."""
    if rec.contact_depth_patches_dir is None:
        return 0
    left = list_depth_files(rec.contact_depth_patches_dir, "cam_left")
    right = list_depth_files(rec.contact_depth_patches_dir, "cam_right")
    li = set(_contact_indices(left, contact_max_m, far_clip_m))
    ri = set(_contact_indices(right, contact_max_m, far_clip_m))
    return 2 * len(li & ri)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="/d2t_data/fruits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-samples", type=int, default=40,
                    help="instance eligibility threshold (both-contact samples)")
    ap.add_argument("--contact-max-m", type=float, default=0.04)
    ap.add_argument("--far-clip-m", type=float, default=10.0)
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
        n = count_samples(rec, args.contact_max_m, args.far_clip_m)
        counts_by_type[type_of(rec)][instance_of(rec)] = (
            counts_by_type[type_of(rec)].get(instance_of(rec), 0) + n
        )

    rule = (
        f"instance eligible if >= {args.min_samples} both-contact samples "
        f"(contact_max_m={args.contact_max_m}); types with >= 2 eligible instances "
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
