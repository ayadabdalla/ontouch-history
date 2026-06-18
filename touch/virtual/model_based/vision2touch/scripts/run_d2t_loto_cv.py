"""Leave-one-type-out cross-validation runner for D2T training.

For each object type that has val/test entries in the frozen split file, trains
a model from scratch with that type excluded from train/val (``split.holdout_type``)
and evaluates on the held-out type's dev instances. Aggregates per-fold metrics
into a summary table and JSON.

Protocol reminder: run this ONCE, after all development (hyperparameters,
architecture, thresholds) is frozen against the val instances. The first look
at these numbers is the experiment's end, not a checkpoint. The frozen 'test'
role instances are never touched here — they belong to the final
``eval_test: true`` run.

Usage:
    python run_d2t_loto_cv.py [--cfg ../cfg/train_unet.yaml] [--types kiwi orange ...]
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from touch.dataset.splits import load_split
from touch.virtual.model_based.vision2touch.scripts.train_d2t import main as train_main

DEFAULT_CFG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../cfg/train_unet.yaml"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--types", nargs="*", default=None,
                    help="fold types to run (default: every type with a val entry in the split file)")
    args = ap.parse_args()

    base_cfg = OmegaConf.load(args.cfg)
    if not (base_cfg.get("split", None) and base_cfg.split.get("file", None)):
        raise SystemExit("Config must set split.file — LOTO CV requires the frozen split.")
    if base_cfg.split.get("eval_test", False):
        raise SystemExit("split.eval_test must be false for CV — the frozen test role is reserved for the final run.")

    split = load_split(base_cfg.split.file)
    fold_types = args.types or sorted((split["splits"].get("val") or {}).keys())

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    cv_dir = Path(base_cfg.outdir) / f"loto_cv_{stamp}"
    cv_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cv] folds: {fold_types}\n[cv] summary dir: {cv_dir}")

    results = {}
    for typ in fold_types:
        print(f"\n[cv] ===== fold: holdout '{typ}' =====")
        cfg = OmegaConf.merge(base_cfg)  # deep copy
        cfg.split.holdout_type = typ
        cfg.run_name = f"loto_{typ}"
        results[typ] = train_main(cfg, args.cfg)
        # Persist incrementally so a crashed sweep keeps completed folds.
        with open(cv_dir / "summary.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n[cv] ===== leave-one-type-out summary =====")
    print(f"{'held-out type':14} {'test L1':>8} {'test PSNR':>9} {'n_test':>6} {'n_train':>7}")
    for typ, r in results.items():
        print(f"{typ:14} {r['test_l1']:>8.4f} {r['test_psnr']:>9.2f} {r['n_test']:>6} {r['n_train']:>7}")
    n = len(results)
    print(f"{'MEAN':14} {sum(r['test_l1'] for r in results.values())/n:>8.4f} "
          f"{sum(r['test_psnr'] for r in results.values())/n:>9.2f}")
    print(f"[cv] summary written to {cv_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
