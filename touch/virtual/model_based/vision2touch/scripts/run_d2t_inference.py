"""
Run Depth-to-Touch inference using a trained D2T checkpoint.

Usage:
    python run_d2t_inference.py

Configure via: touch/virtual/model_based/vision2touch/cfg/inference_unet.yaml

This script can:
    1. Run inference on a dataset (using the same dataset format as training)
    2. Compute metrics (L1, PSNR) if ground truth is available
    3. Save predictions and side-by-side comparison panels

Split selection mirrors train_d2t.py: with ``split.file`` set, ``split.role``
picks the frozen instance role to evaluate ("train" / "val" / "test" — test is
the frozen final-eval set, touch it once only). With ``split.file: null`` it
falls back to the legacy random sample-level split (dev only; temporal leakage).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from omegaconf import OmegaConf

from torch.utils.data import DataLoader, Subset

from touch.dataset.d2t_dataset import D2TDataset
from touch.dataset.splits import load_split, make_instance_discovery, split_instances
from touch.virtual.model_based.vision2touch.inference.d2t_inference import D2TInference
from touch.virtual.model_based.vision2touch.utils.d2t_utils import ensure_dir, set_seed


def build_dataset(args, discovery=None):
    kwargs = dict(
        source=args.base,
        contact_threshold=args.contact_threshold,
        contact_window=args.contact_window,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        subtract_background=args.subtract_background,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.img_size),
    )
    if discovery is not None:
        kwargs["discovery"] = discovery
    return D2TDataset(**kwargs)


def build_eval_dataset(args):
    """Return (dataset, split_name) for the configured split."""
    split_file = args.split.get("file", None)
    if split_file:
        role = args.split.get("role", "val")
        instances = split_instances(load_split(split_file), role)
        print(f"[split] file={split_file} role={role}")
        print(f"[split] instances: {sorted(instances)}")
        ds = build_dataset(args, discovery=make_instance_discovery(instances))
        return ds, role

    # Legacy random sample-level split (temporal leakage; dev only).
    role = args.split.get("role", "test")
    ds_full = build_dataset(args)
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
    return Subset(ds_full, splits[role]), role


def main():
    cfg_dir = Path(__file__).resolve().parents[1] / "cfg"
    args = OmegaConf.load(cfg_dir / "inference_unet.yaml")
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
    ds, split_name = build_eval_dataset(args)
    print(f"Running inference on '{split_name}' split: {len(ds)} samples")

    # Create dataloader
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Run inference
    split_outdir = outdir / split_name
    ensure_dir(split_outdir)

    print("Running inference...")
    mean_l1, mean_psnr = inferencer.predict_loader(
        loader,
        output_dir=split_outdir,
        save_panels=args.save_panels,
        limit=args.limit,
    )

    # Print and save metrics
    print(f"\nResults on '{split_name}' split:")
    print(f"  L1 Loss: {mean_l1:.4f}")
    print(f"  PSNR:    {mean_psnr:.2f} dB")

    metrics = {
        "split": split_name,
        "num_samples": len(ds) if args.limit < 0 else min(args.limit, len(ds)),
        "l1_loss": mean_l1,
        "psnr": mean_psnr,
    }
    with open(split_outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nPredictions saved to: {split_outdir}")


if __name__ == "__main__":
    main()
