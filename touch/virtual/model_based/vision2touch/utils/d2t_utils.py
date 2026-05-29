from __future__ import annotations
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------- Utilities ----------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """PSNR for tensors in [0,1]. Returns scalar tensor (mean over batch)."""
    mse = F.mse_loss(x, y, reduction="none").mean(dim=(1, 2, 3))
    val = 20 * torch.log10(torch.tensor(1.0, device=x.device)) - 10 * torch.log10(mse + eps)
    return val.mean()