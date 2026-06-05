from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
from torchvision import utils as vutils

from touch.virtual.model_based.vision2touch.models.d2t import ARCH_REGISTRY, D2TModel
from touch.virtual.model_based.vision2touch.utils.d2t_utils import ensure_dir


class D2TInference:
    """Inference wrapper for any D2TModel checkpoint."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: Union[str, torch.device, None] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._load_model()

    def _load_model(self) -> None:
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.in_ch = ckpt.get("in_ch", 1)
        self.img_size = ckpt.get("img_size", [256, 256])
        self.epoch = ckpt.get("epoch", -1)

        arch = ckpt.get("arch", "unet")
        if arch not in ARCH_REGISTRY:
            raise ValueError(f"Unknown D2T arch '{arch}'. Known: {list(ARCH_REGISTRY)}")
        arch_kwargs = ckpt.get("arch_kwargs", {"out_ch": 3, "base": 128, "bilinear": True})

        self.model: D2TModel = ARCH_REGISTRY[arch](in_ch=self.in_ch, **arch_kwargs)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """depth [B, C, H, W] in [0,1] → touch RGB [B, 3, H, W] in [0,1]"""
        x = x.to(self.device)
        return self.model(x).clamp(0, 1)

    @torch.no_grad()
    def predict_numpy(self, depth: np.ndarray, normalize: bool = True) -> np.ndarray:
        """depth numpy [H,W] or [H,W,C] → RGB uint8 [H,W,3]"""
        if depth.ndim == 2:
            depth = depth[..., np.newaxis]

        if normalize:
            depth = depth.astype(np.float32)
            if depth.max() > 1.0:
                depth = depth / 255.0

        h, w = depth.shape[:2]
        target_h, target_w = self.img_size
        if (h, w) != (target_h, target_w):
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if depth.ndim == 2:
                depth = depth[..., np.newaxis]

        x = torch.from_numpy(depth).permute(2, 0, 1).unsqueeze(0).float()
        y_hat = self.predict(x)
        output = y_hat[0].cpu().permute(1, 2, 0).numpy()
        return (output * 255).clip(0, 255).astype(np.uint8)

    @torch.no_grad()
    def predict_loader(
        self,
        loader: torch.utils.data.DataLoader,
        output_dir: Union[str, Path, None] = None,
        save_panels: bool = True,
        limit: int = -1,
    ) -> Tuple[float, float]:
        """Returns (mean_l1, mean_psnr) over the loader."""
        import torch.nn.functional as F
        from touch.virtual.model_based.vision2touch.utils.d2t_utils import psnr

        if output_dir is not None:
            output_dir = Path(output_dir)
            pred_dir = output_dir / "predictions"
            ensure_dir(pred_dir)
            if save_panels:
                panel_dir = output_dir / "panels"
                ensure_dir(panel_dir)

        total_l1 = 0.0
        total_psnr = 0.0
        steps = 0
        saved = 0

        for batch_idx, batch in enumerate(loader):
            x, y, meta = batch
            x = x.to(self.device)
            y = y.to(self.device)

            y_hat = self.predict(x)

            total_l1 += F.l1_loss(y_hat, y).item()
            total_psnr += psnr(y_hat, y).item()
            steps += 1

            if output_dir is not None:
                y_hat_cpu = y_hat.cpu()

                if isinstance(meta, dict):
                    B = x.size(0)
                    metas = [
                        {k: (meta[k][i] if isinstance(meta[k], (list, tuple)) else meta[k]) for k in meta}
                        for i in range(B)
                    ]
                else:
                    metas = meta

                for i in range(y_hat_cpu.size(0)):
                    m = metas[i] if isinstance(metas, list) else {}
                    side = m.get("side", "?")
                    frame = m.get("frame_idx", saved)
                    vutils.save_image(y_hat_cpu[i], pred_dir / f"{saved:06d}_side-{side}_frame-{frame}.png")
                    saved += 1
                    if 0 < limit <= saved:
                        break

                if save_panels:
                    self._save_panel(batch_idx, x.cpu(), y.cpu(), y_hat_cpu, panel_dir)

            if 0 < limit <= saved:
                break

        return total_l1 / max(steps, 1), total_psnr / max(steps, 1)

    def _save_panel(self, batch_idx, x, y, y_hat, panel_dir) -> None:
        x_vis = self._depth_to_turbo(x.clamp(0, 1))
        panels = torch.cat([x_vis, y.clamp(0, 1), y_hat.clamp(0, 1)], dim=-1)
        grid = vutils.make_grid(panels, nrow=4, padding=2)
        vutils.save_image(grid, panel_dir / f"batch_{batch_idx:05d}.png")

    @staticmethod
    def _depth_to_turbo(x: torch.Tensor) -> torch.Tensor:
        """[B,1,H,W] → [B,3,H,W] Turbo colormap"""
        x = x.detach().cpu().clamp(0, 1)
        B, C, H, W = x.shape
        if C == 3:
            return x
        rgb_list = []
        for i in range(B):
            g = (x[i, 0].numpy() * 255.0).round().astype(np.uint8)
            bgr = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
        return torch.stack(rgb_list, dim=0)

    def __repr__(self) -> str:
        return (
            f"D2TInference(checkpoint='{self.checkpoint_path}', "
            f"device={self.device}, in_ch={self.in_ch}, img_size={self.img_size})"
        )
