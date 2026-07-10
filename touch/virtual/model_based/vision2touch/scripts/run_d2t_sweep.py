"""W&B Bayesian sweep launcher for D2T hyperparameter tuning.

Creates (or resumes) a sweep and runs ``count`` trials. Each trial:
  1. wandb.init() — the sweep agent injects sampled hyperparams into wandb.config
  2. Merges sweep params over the base train_unet.yaml config
  3. Calls _train_body() — full train/val loop, logs val/l1 to the sweep run

After the sweep, pick the best run in the W&B UI and copy its hyperparameters
back to train_unet.yaml before freezing and running LOTO CV.

Usage:
    python run_d2t_sweep.py [--cfg ../cfg/train_unet.yaml]
                            [--sweep-cfg ../cfg/sweep_d2t.yaml]
                            [--count 20]
                            [--sweep-id <existing-sweep-id>]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import wandb
from omegaconf import OmegaConf

from touch.virtual.model_based.vision2touch.scripts.train_d2t import _train_body
from touch.virtual.model_based.vision2touch.utils.d2t_utils import ensure_dir

DEFAULT_CFG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../cfg/train_unet.yaml"
)
DEFAULT_SWEEP_CFG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../cfg/sweep_d2t.yaml"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--sweep-cfg", default=DEFAULT_SWEEP_CFG)
    ap.add_argument("--count", type=int, default=20, help="number of sweep trials")
    ap.add_argument("--sweep-id", default=None, help="resume an existing sweep by ID")
    args = ap.parse_args()

    base_cfg = OmegaConf.load(args.cfg)
    sweep_cfg = OmegaConf.to_container(OmegaConf.load(args.sweep_cfg), resolve=True)

    def agent_fn() -> None:
        run = wandb.init(
            project="depth_to_touch",
            group="sweep_d2t",
            tags=["2026-07-08", "fp-renders"],
        )
        cfg = OmegaConf.merge(base_cfg, OmegaConf.create(dict(run.config)))
        outdir = Path(cfg.outdir) / f"sweep_{run.id}"
        ensure_dir(outdir)
        _train_body(cfg, outdir, cfg_path=args.cfg)
        wandb.finish()

    sweep_id = args.sweep_id or wandb.sweep(sweep_cfg, project="depth_to_touch")
    print(f"[sweep] id={sweep_id}  count={args.count}")
    wandb.agent(sweep_id, function=agent_fn, count=args.count)


if __name__ == "__main__":
    main()
