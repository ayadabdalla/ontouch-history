"""
Run Depth-to-Touch inference using a trained UNet checkpoint.

Usage:
    python run_d2t_inference.py

Configure via: imagine2touch_session/cfg/inference_unet.yaml

This script can:
    1. Run inference on a dataset (using the same dataset format as training)
    2. Compute metrics (L1, PSNR) if ground truth is available
    3. Save predictions and side-by-side comparison panels
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from omegaconf import OmegaConf

import torch
from torch.utils.data import DataLoader, Subset

from touch.dataset.d2t_dataset import D2TDataset
from touch.virtual.model_based.vision2touch.inference.d2t_inference import D2TInference
from touch.virtual.model_based.vision2touch.utils.d2t_utils import ensure_dir, set_seed


def main():
    repo_dir = Path(__file__).resolve().parents[2].as_posix()
    args = OmegaConf.load(f"{repo_dir}/D2T/cfg/inference_unet.yaml")
    set_seed(args.seed)

    # Initialize inference class
    print(f"Loading checkpoint: {args.checkpoint}")
    inferencer = D2TInference(args.checkpoint)
    print(f"Model loaded: {inferencer}")

    # Setup output directory
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    # Save inference config
    with open(outdir / "inference_config.json", "w") as f:
        json.dump(OmegaConf.to_container(args, resolve=True), f, indent=2)

    # Build dataset
    print(f"Loading dataset from: {args.base}")
    ds_full = D2TDataset(
        source=args.base,
        contact_max_m=args.contact_max_m,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.img_size),
    )
    print(f"Dataset size: {len(ds_full)}")

    # Create data splits (same logic as training for reproducibility)
    N = len(ds_full)
    idx = list(range(N))
    random.Random(args.seed).shuffle(idx)
    n_test = int(N * args.test_split)
    n_val = int(N * args.val_split)
    n_train = N - n_val - n_test

    splits = {
        "train": idx[:n_train],
        "val": idx[n_train:n_train + n_val],
        "test": idx[n_train + n_val:],
        "all": idx,
    }

    # Select split
    split_idx = splits[args.split]
    ds = Subset(ds_full, split_idx)
    print(f"Running inference on '{args.split}' split: {len(ds)} samples")

    # Create dataloader
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Run inference
    split_outdir = outdir / args.split
    ensure_dir(split_outdir)

    print("Running inference...")
    mean_l1, mean_psnr = inferencer.predict_loader(
        loader,
        output_dir=split_outdir,
        save_panels=args.save_panels,
        limit=args.limit,
    )

    # Print and save metrics
    print(f"\nResults on '{args.split}' split:")
    print(f"  L1 Loss: {mean_l1:.4f}")
    print(f"  PSNR:    {mean_psnr:.2f} dB")

    metrics = {
        "split": args.split,
        "num_samples": len(ds) if args.limit < 0 else min(args.limit, len(ds)),
        "l1_loss": mean_l1,
        "psnr": mean_psnr,
    }
    with open(split_outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nPredictions saved to: {split_outdir}")


if __name__ == "__main__":
    main()
