"""
Train a Depth→Touch image model

- Loads frames via D2TDataset (contact-filtered, rotated, normalized depth).
- Splits into train/val/test.
- Trains a small UNet to predict Digit RGB from depth input (1ch or 3ch Turbo).
- Saves best checkpoint + sample predictions each epoch.

Notes:
- Set `--use-colormap` in config if your dataset returns Turbo 3ch inputs. Otherwise it uses 1ch depth.
- image size 256 tested
"""
# from __future__ import annotations
from omegaconf import OmegaConf
import json
import os
import random
from pathlib import Path
from typing import Tuple
import numpy as np
from datetime import datetime

import wandb
from tqdm import tqdm  # Add tqdm for progress bars

# ---------- import your dataset (make sure the file is in PYTHONPATH) ----------
from touch.dataset.d2t_dataset import D2TDataset
from touch.dataset.splits import load_split, make_instance_discovery, split_instances
from touch.virtual.model_based.vision2touch.utils.d2t_utils import ensure_dir, psnr, set_seed
from touch.virtual.model_based.vision2touch.models.d2t import UNet

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import utils as vutils


# ---------- Masked losses ----------

def weighted_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """L1 loss with per-pixel weight map, normalized by total weight."""
    return (weight * (pred - target).abs()).sum() / weight.sum()


def contact_mask_from_depth(x: torch.Tensor) -> torch.Tensor:
    """Derive binary contact mask from depth input.

    Depth has 0.0 in non-contact (invalid) regions and >0 in contact regions.
    Returns [B, 1, H, W] float mask (1 = contact, 0 = background).
    Works for both 1ch and 3ch (colormap) depth inputs.
    """
    # any channel > 0 means contact
    return (x.sum(dim=1, keepdim=True) > 0).float()


# ---------- High-frequency (Laplacian) loss ----------

class LaplacianHighFreqLoss(nn.Module):
    """L1 loss on Laplacian-filtered images to penalise high-frequency mismatches.

    Uses the 4-connected discrete Laplacian (second-order spatial derivative):
        [[0,  1, 0],
         [1, -4, 1],
         [0,  1, 0]]
    Output is ~0 in smooth regions and large at edges / fine textures,
    so minimising L1 between filtered pred and GT sharpens fine details.
    """

    def __init__(self):
        super().__init__()
        kernel = torch.tensor([[0., 1., 0.],
                               [1., -4., 1.],
                               [0., 1., 0.]])
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Laplacian per channel via depthwise conv."""
        C = x.shape[1]
        k = self.kernel.expand(C, -1, -1, -1)
        return F.conv2d(x, k, padding=1, groups=C)

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor | None = None) -> torch.Tensor:
        lap_pred = self._laplacian(pred)
        lap_target = self._laplacian(target)
        if weight is not None:
            return weighted_l1(lap_pred, lap_target, weight)
        return F.l1_loss(lap_pred, lap_target)


# ---------- SSIM loss ----------

class SSIMLoss(nn.Module):
    """1 − SSIM with a Gaussian window.

    Structure-aware alternative to plain L1: compares local luminance,
    contrast and structure statistics instead of per-pixel error, so it
    rewards keeping local contrast (edges, texture) rather than averaging
    it away. Expects inputs in [0, 1].
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5, channels: int = 3):
        super().__init__()
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(0)
        window = (g.t() @ g).expand(channels, 1, window_size, window_size).contiguous()
        self.register_buffer("window", window)
        self.channels = channels
        self.padding = window_size // 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1, C2 = 0.01 ** 2, 0.03 ** 2  # standard SSIM constants for [0, 1] range
        w = self.window
        mu_p = F.conv2d(pred, w, padding=self.padding, groups=self.channels)
        mu_t = F.conv2d(target, w, padding=self.padding, groups=self.channels)
        mu_p2, mu_t2, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t
        var_p = F.conv2d(pred * pred, w, padding=self.padding, groups=self.channels) - mu_p2
        var_t = F.conv2d(target * target, w, padding=self.padding, groups=self.channels) - mu_t2
        cov = F.conv2d(pred * target, w, padding=self.padding, groups=self.channels) - mu_pt
        ssim = ((2 * mu_pt + C1) * (2 * cov + C2)) / ((mu_p2 + mu_t2 + C1) * (var_p + var_t + C2))
        return 1.0 - ssim.mean()


# ---------- VGG perceptual loss ----------

class VGGPerceptualLoss(nn.Module):
    """L1 in VGG16 feature space (relu1_2, relu2_2, relu3_3).

    Pixel L1 is minimised by the blurry mean of plausible outputs; feature-space
    L1 is not — a blurred image has very different VGG activations from a sharp
    one, so this term pushes predictions toward perceptually sharp textures.
    Expects RGB inputs in [0, 1].
    """

    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in features.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([features[:4], features[4:9], features[9:16]])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred - self.mean) / self.std
        t = (target - self.mean) / self.std
        loss = pred.new_zeros(())
        for s in self.slices:
            p, t = s(p), s(t)
            loss = loss + F.l1_loss(p, t)
        return loss


# ---------- Paired augments (Mirroring two given tensors across the vertical axis) ----------
class PairedHFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y


# ---------- Training / Eval ----------


#recording utils
def save_sample_grid(
    epoch: int,
    x: torch.Tensor,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    outdir: Path,
    limit: int = 8,
):
    """
    Save a grid of sample predictions: vertical triplets of (input | GT | Pred).
    Always moves tensors to CPU for saving."""

    outdir = outdir / "samples"
    ensure_dir(outdir)
    # Ensure everything is on CPU for grid ops
    x = x.detach().cpu().clamp(0, 1)
    y = y.detach().cpu().clamp(0, 1)
    y_hat = y_hat.detach().cpu().clamp(0, 1)

    n = min(x.size(0), limit)
    rows = []
    for i in range(n):
        xi = x[i]
        yi = y[i]
        pi = y_hat[i]
        if xi.size(0) == 1:  # 1ch -> 3ch for grid
            xi = xi.repeat(3, 1, 1)
        row = torch.cat(
            [xi, yi, pi], dim=-2
        )  # vertical concat (H stacked i.e.(row output)): (C, 3*H, W)
        rows.append(row)
    grid = vutils.make_grid(torch.stack(rows, dim=0), nrow=4, padding=2) # 4 samples of vertically stacked [input | GT | Pred]
    vutils.save_image(grid, outdir / f"epoch_{epoch:03d}.png")

def save_batch_panels(
    epoch: int,
    split: str,
    batch_idx: int,
    x: torch.Tensor,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    outdir: Path,
):
    """Save a side-by-side panel: [Depth(vis) | GT | Pred]. Always moves tensors to CPU for saving."""
    vis_dir = outdir / "panels" / split / f"epoch_{epoch:03d}"
    ensure_dir(vis_dir)

    # Move tensors to CPU first (avoid device mismatch on cat/grid)
    x_cpu = x.detach().cpu().clamp(0, 1)
    y_cpu = y.detach().cpu().clamp(0, 1)
    yhat_cpu = y_hat.detach().cpu().clamp(0, 1)

    # Depth visualization (Turbo if 1ch)
    x_vis = depth_to_turbo_tensor(x_cpu)

    # Compose horizontal triplets for the whole batch
    panels = torch.cat([x_vis, y_cpu, yhat_cpu], dim=-1)  # (B, C, H, 3W)
    grid = vutils.make_grid(panels, nrow=4, padding=2)
    vutils.save_image(grid, vis_dir / f"batch_{batch_idx:05d}.png")

def dump_predictions(# Modify the run_epoch function to include tqdm

    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    outdir: Path,
    split: str,
    epoch: int | str = "final",
    limit: int = -1,
):
    """Run inference on a loader and save predictions and side-by-side panels.
    - Predictions saved under: outdir/preds/{split}/epoch_xxx/ These are individual predictions with  indexes in the original dataset.
    - Panels saved under:      outdir/panels/{split}/epoch_xxx/ These are grids of select side-by-side (input | GT | Pred) for each batch.
    """
    model.eval()
    pred_dir = (
        outdir / "preds" / split / f"epoch_{epoch}"
        if isinstance(epoch, int)
        else outdir / "preds" / split / str(epoch)
    )
    ensure_dir(pred_dir)

    saved = 0
    with torch.no_grad():
        for b, batch in enumerate(loader):
            x, y, meta = batch
            x = x.to(device)
            # forward
            y_hat = model(x).clamp(0, 1)
            # Save a panel for this batch
            save_batch_panels(
                epoch if isinstance(epoch, int) else 0, split, b, x, y, y_hat, outdir
            )

            # Unpack meta (handle dict-of-lists or list-of-dicts)
            if isinstance(meta, dict):
                B = x.size(0)
                metas = [
                    {
                        k: (
                            meta[k][i]
                            if isinstance(meta[k], (list, tuple))
                            else meta[k]
                        )
                        for k in meta
                    }
                    for i in range(B)
                ]
            else:
                metas = meta

            # Save predicted RGB images individually (PNG)
            y_hat_cpu = y_hat.detach().cpu()
            for i in range(y_hat_cpu.size(0)):
                m = metas[i] if isinstance(metas, list) else {}
                side = m.get("side", "?")
                frame = m.get("frame_idx", i)
                fname = f"{saved:06d}_side-{side}_frame-{frame}.png"
                vutils.save_image(y_hat_cpu[i], pred_dir / fname)
                saved += 1
                if 0 < limit <= saved:
                    return

# visualization utils
def depth_to_turbo_tensor(x: torch.Tensor) -> torch.Tensor:
    """Convert depth batch [B,1,H,W]∈[0,1] to RGB [B,3,H,W] with Turbo colormap for visualization."""
    x = x.detach().cpu().clamp(0, 1)
    B, C, H, W = x.shape
    if C == 3:
        return x  # already RGB
    rgb_list = []
    for i in range(B):
        g = (x[i, 0].numpy() * 255.0).round().astype(np.uint8)
        bgr = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    return torch.stack(rgb_list, dim=0)

#training utils
def run_epoch(
    model,
    loader,
    optimizer,
    device,
    scaler=None,
    train=True,
    max_steps=-1,
    augment: PairedHFlip | None = None,
    hf_loss_fn: LaplacianHighFreqLoss | None = None,
    hf_weight: float = 0.0,
    mask_alpha: float = 0.0,
    ssim_loss_fn: "SSIMLoss | None" = None,
    ssim_weight: float = 0.0,
    perc_loss_fn: "VGGPerceptualLoss | None" = None,
    perc_weight: float = 0.0,
):
    if train:
        model.train()
    else:
        model.eval()

    total_l1 = 0.0
    total_hf = 0.0
    total_ssim = 0.0
    total_perc = 0.0
    total_psnr = 0.0
    steps = 0
    use_mask = mask_alpha > 0
    use_hf = hf_loss_fn is not None and hf_weight > 0
    use_ssim = ssim_loss_fn is not None and ssim_weight > 0
    use_perc = perc_loss_fn is not None and perc_weight > 0

    # Enable AMP only if a scaler is provided *and* enabled
    amp_enabled = scaler is not None and getattr(scaler, "is_enabled", lambda: False)()

    # Add tqdm progress bar
    loop = tqdm(loader, desc="Training" if train else "Validation", leave=False)

    for batch in loop:
        x, y, _meta = batch  # x: [B,C,H,W] (depth), y: [B,3,H,W] (digit)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if augment is not None and train:
            x, y = augment(x, y)

        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=amp_enabled
        ):
            y_hat = model(x)

            # Build per-pixel weight map from depth contact mask
            if use_mask:
                mask = contact_mask_from_depth(x)      # [B, 1, H, W]
                weight = 1.0 + mask_alpha * mask        # bg=1, contact=1+α
                l1 = weighted_l1(y_hat, y, weight)
            else:
                weight = None
                l1 = F.l1_loss(y_hat, y)

            loss = l1
            if use_hf:
                hf = hf_loss_fn(y_hat, y, weight=weight)
                loss = loss + hf_weight * hf
            if use_ssim:
                ssim = ssim_loss_fn(y_hat, y)
                loss = loss + ssim_weight * ssim
            if use_perc:
                perc = perc_loss_fn(y_hat, y)
                loss = loss + perc_weight * perc

        if train:
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            batch_psnr = psnr(y_hat.detach(), y)
            if use_hf:
                total_hf += float(hf.detach().item())
            if use_ssim:
                total_ssim += float(ssim.detach().item())
            if use_perc:
                total_perc += float(perc.detach().item())

        total_l1 += float(l1.detach().item())
        total_psnr += float(batch_psnr.detach().item())
        steps += 1

        # Update tqdm progress bar
        postfix = {"L1": total_l1 / steps, "PSNR": total_psnr / steps}
        if use_hf:
            postfix["HF"] = total_hf / steps
        if use_ssim:
            postfix["SSIM"] = total_ssim / steps
        if use_perc:
            postfix["Perc"] = total_perc / steps
        loop.set_postfix(**postfix)

        if (max_steps > 0) and (steps >= max_steps):
            break

    extras = {}
    if steps > 0:
        if use_hf:
            extras["hf_loss"] = total_hf / steps
        if use_ssim:
            extras["ssim_loss"] = total_ssim / steps
        if use_perc:
            extras["perc_loss"] = total_perc / steps
    return total_l1 / steps, total_psnr / steps, extras


# ---------- Main ----------


def build_split_datasets(args):
    """Build (train, val, test) D2TDatasets from a frozen instance split file.

    Controlled by the ``split`` config block:
      file                 path to the frozen split YAML (see touch/dataset/splits.py)
      holdout_type         LOTO fold: exclude this type from train/val and test on
                           its dev (train+val role) instances instead
      eval_test            evaluate on the frozen 'test' role instances — final
                           run only, after all development is frozen
      include_val_in_train fold val instances back into train (final run only;
                           val-based checkpoint selection is meaningless then —
                           train for a fixed epoch budget chosen beforehand)
    """
    split = load_split(args.split.file)
    holdout = args.split.get("holdout_type", None)
    eval_test = bool(args.split.get("eval_test", False))
    include_val_in_train = bool(args.split.get("include_val_in_train", False))
    exclude = (holdout,) if holdout else ()

    train_roles = ("train", "val") if include_val_in_train else ("train",)
    train_insts = split_instances(split, train_roles, exclude_types=exclude)
    val_insts = split_instances(split, "val", exclude_types=exclude)
    if holdout:
        test_insts = split_instances(split, ("train", "val"), only_types=(holdout,))
        if not test_insts:
            raise ValueError(f"holdout_type '{holdout}' has no dev instances in {args.split.file}")
    elif eval_test:
        test_insts = split_instances(split, "test")
    else:
        # Development: never touch the test role; report val twice instead.
        test_insts = val_insts

    def build(instances):
        return D2TDataset(
            source=args.base,
            discovery=make_instance_discovery(instances),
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

    print(f"[split] file={args.split.file} holdout_type={holdout} eval_test={eval_test}")
    print(f"[split] train instances: {sorted(train_insts)}")
    print(f"[split] val instances:   {sorted(val_insts)}")
    print(f"[split] test instances:  {sorted(test_insts)}")
    return build(train_insts), build(val_insts), build(test_insts)


def build_random_sample_datasets(args):
    """Legacy random sample-level split. Leaks temporally adjacent frames across
    splits — use the frozen instance split (``split.file``) for any reportable run."""
    ds_full = D2TDataset(
        source=args.base,
        contact_threshold=args.contact_threshold,
        contact_window=args.contact_window,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.img_size),
    )

    N = len(ds_full)
    idx = list(range(N))
    random.Random(args.seed).shuffle(idx)

    # --- handle tiny dataset after aggressive filtering ---
    if N <= 20:
        print("[train] small dataset detected, forcing safe split")

        # always keep 1 test sample
        test_idx = idx[:1]
        remaining = idx[1:]

        if len(remaining) >= 2:
            train_idx = remaining[:-1]
            val_idx   = remaining[-1:]
        elif len(remaining) == 1:
            train_idx = remaining
            val_idx   = remaining
        else:
            train_idx = test_idx
            val_idx   = test_idx

    else:

    # Deterministic split
        n_test = int(N * args.test_split)
        n_val = int(N * args.val_split)
        n_train = N - n_val - n_test
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]

    return Subset(ds_full, train_idx), Subset(ds_full, val_idx), Subset(ds_full, test_idx)


def _train_body(args, outdir: Path, cfg_path: str | None = None) -> dict:
    """Core training loop — wandb must already be initialized before calling."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(outdir / "hparams.json", "w") as f:
        json.dump(OmegaConf.to_container(args, resolve=True), f, indent=2)
    if cfg_path:
        wandb.save(cfg_path, policy="now")

    # Build datasets: frozen instance split when configured, legacy random otherwise
    if args.get("split", None) and args.split.get("file", None):
        ds_train, ds_val, ds_test = build_split_datasets(args)
    else:
        ds_train, ds_val, ds_test = build_random_sample_datasets(args)
    print(f"[train] samples: train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")

    in_ch = 3 if args.use_colormap else 1

    # DataLoaders
    train_loader = DataLoader(
        ds_train,
        batch_size=min(args.batch_size, len(ds_train)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=min(args.batch_size, len(ds_val)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=min(args.batch_size, len(ds_test)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # Model/Optim
    model_base = int(args.get("model_base", 128))
    model = UNet(in_ch=in_ch, out_ch=3, base=model_base, bilinear=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UNet base={model_base} params={n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(enabled=args.amp)

    best_val = float("inf")

    # Optional simple paired augmentation
    augment = PairedHFlip(p=0.5)

    # Auxiliary losses and contact-mask weighting
    hf_weight = float(args.get("hf_weight", 0.0))
    hf_loss_fn = LaplacianHighFreqLoss().to(device) if hf_weight > 0 else None
    ssim_weight = float(args.get("ssim_weight", 0.0))
    ssim_loss_fn = SSIMLoss().to(device) if ssim_weight > 0 else None
    perc_weight = float(args.get("perc_weight", 0.0))
    perc_loss_fn = VGGPerceptualLoss().to(device) if perc_weight > 0 else None
    mask_alpha = float(args.get("mask_alpha", 0.0))
    loss_kwargs = dict(
        hf_loss_fn=hf_loss_fn, hf_weight=hf_weight,
        ssim_loss_fn=ssim_loss_fn, ssim_weight=ssim_weight,
        perc_loss_fn=perc_loss_fn, perc_weight=perc_weight,
        mask_alpha=mask_alpha,
    )

    for epoch in range(1, args.epochs + 1):
        train_l1, train_psnr, train_extras = run_epoch(
            model,
            train_loader,
            opt,
            device,
            scaler=scaler,
            train=True,
            max_steps=args.max_train_steps,
            augment=augment,
            **loss_kwargs,
        )
        with torch.no_grad():
            val_l1, val_psnr, val_extras = run_epoch(
                model, val_loader, opt, device, scaler=None, train=False,
                **loss_kwargs,
            )

        extras_str = "".join(
            f" {k.replace('_loss', '').upper()}={v:.4f}" for k, v in train_extras.items()
        )
        print(
            f"Epoch {epoch:03d} | train L1={train_l1:.4f}{extras_str} PSNR={train_psnr:.2f} | val L1={val_l1:.4f} PSNR={val_psnr:.2f}"
        )

        # Log metrics to wandb
        log_dict = {
            "epoch": epoch,
            "train/l1": train_l1,
            "train/psnr": train_psnr,
            "val/l1": val_l1,
            "val/psnr": val_psnr,
        }
        for k, v in train_extras.items():
            log_dict[f"train/{k}"] = v
        for k, v in val_extras.items():
            log_dict[f"val/{k}"] = v
        wandb.log(log_dict)

        # Save best
        if val_l1 < best_val:
            best_val = val_l1
            ensure_dir(outdir / "checkpoints")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "best_val": best_val,
                    "in_ch": in_ch,
                    # plain list: ListConfig breaks torch.load(weights_only=True)
                    "img_size": [int(v) for v in args.img_size],
                    "arch": "unet",
                    "arch_kwargs": {"out_ch": 3, "base": model_base, "bilinear": True},
                },
                outdir / "checkpoints/best.pt",
            )

        # Save sample predictions + panels and limited per-epoch dumps
        if (epoch % args.save_every) == 0:
            model.eval()
            # one quick grid from first val batch
            for batch in val_loader:
                x, y, _ = batch
                x = x.to(device)
                with torch.no_grad():
                    y_hat = model(x)
                save_sample_grid(
                    epoch, x.cpu(), y, y_hat.cpu(), outdir, limit=args.vis_val_limit
                )
                break
            # dump a limited number of validation predictions and panels
            dump_predictions(
                model,
                val_loader,
                device,
                outdir,
                split="val",
                epoch=epoch,
                limit=args.vis_val_limit,
            )

    # Final test eval using best checkpoint
    ckpt = torch.load(outdir / "checkpoints/best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with torch.no_grad():
        test_l1, test_psnr, test_extras = run_epoch(
            model, test_loader, opt, device, scaler=None, train=False,
            **loss_kwargs,
        )
    extras_str = "".join(
        f" {k.replace('_loss', '').upper()}={v:.4f}" for k, v in test_extras.items()
    )
    print(f"TEST | L1={test_l1:.4f}{extras_str} PSNR={test_psnr:.2f}")

    # Log test metrics to wandb
    test_log = {"test/l1": test_l1, "test/psnr": test_psnr}
    for k, v in test_extras.items():
        test_log[f"test/{k}"] = v
    wandb.log(test_log)

    # Save a final test preview grid (first batch)
    for batch in test_loader:
        x, y, _ = batch
        x = x.to(device)
        with torch.no_grad():
            y_hat = model(x)
        save_sample_grid(
            epoch=999,
            x=x.cpu(),
            y=y,
            y_hat=y_hat.cpu(),
            outdir=outdir,
            limit=args.vis_val_limit,
        )
        break

    # Dump and save ALL test predictions (+ panels). Limit via --save-test-limit
    dump_predictions(
        model,
        test_loader,
        device,
        outdir,
        split="test",
        epoch="final",
        limit=args.save_test_limit,
    )

    return {
        "outdir": str(outdir),
        "best_val_l1": best_val,
        "test_l1": test_l1,
        "test_psnr": test_psnr,
        "n_train": len(ds_train),
        "n_val": len(ds_val),
        "n_test": len(ds_test),
    }


def main(args, cfg_path: str | None = None) -> dict:
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = args.get("run_name", None)
    outdir = Path(args.outdir) / (f"{run_name}_{run_id}" if run_name else run_id)
    ensure_dir(outdir)
    wandb.init(
        group="touch_utn",
        project="depth_to_touch",
        config=OmegaConf.to_container(args, resolve=True),
        name=outdir.name,
        tags=["2026-06-25"],
    )
    result = _train_body(args, outdir, cfg_path)
    wandb.finish()
    return result


if __name__ == "__main__":
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../cfg/train_unet.yaml")
    main(OmegaConf.load(cfg_path), cfg_path)
