from functools import partial
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
from tactile_ssl.downstream_task import ForceFieldDecoder, ForceFieldModule
from tactile_ssl.model import vit_base, vit_large, vit_small

_VIT_FACTORY = {
    "small": vit_small,
    "base": vit_base,
    "large": vit_large,
}

_SSL_LOSS_DEFAULTS = {
    "with_mask_supervision": False,
    "with_sl_supervision": False,
    "with_ssim": True,
    "disparity_smoothness": 1e-3,
    "min_depth": 0.1,
    "max_depth": 100.0,
}


class SparshForceEstimator:
    """Loads a Sparsh ForceFieldModule from checkpoints and runs force field prediction."""

    def __init__(
        self,
        task_checkpoint: Union[str, Path],
        encoder_checkpoint: Union[str, Path],
        encoder_type: str = "dino",
        ssl_model_size: str = "base",
        img_size: Tuple[int, int] = (224, 224),
        in_chans: int = 6,
        device: Union[str, torch.device, None] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if ssl_model_size not in _VIT_FACTORY:
            raise ValueError(
                f"Unknown ssl_model_size '{ssl_model_size}'. Known: {list(_VIT_FACTORY)}"
            )

        self._ssl_model_size = ssl_model_size
        self._img_size = img_size

        ssl_config = {
            "img_sz": list(img_size),
            "pose_estimator": {"num_encoder_layers": 18},
            "loss": _SSL_LOSS_DEFAULTS,
        }
        encoder = _VIT_FACTORY[ssl_model_size](
            img_size=list(img_size),
            in_chans=in_chans,
            pos_embed_fn="sinusoidal",
            num_register_tokens=1,
        )
        decoder = ForceFieldDecoder(
            image_size=(in_chans, img_size[0], img_size[1]),
            embed_dim=ssl_model_size,
        )
        self.model = ForceFieldModule(
            model_encoder=encoder,
            model_task=decoder,
            optim_cfg=partial(torch.optim.Adam, lr=1e-4),
            scheduler_cfg=None,
            checkpoint_encoder=str(encoder_checkpoint),
            checkpoint_task=str(task_checkpoint),
            train_encoder=False,
            encoder_type=encoder_type,
            ssl_config=ssl_config,
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, mode: str = "normal_shear"
    ) -> Dict[str, torch.Tensor]:
        """[B, C, H, W] → dict with 'normal' and/or 'shear' keys."""
        return self.model(x.to(self.device), mode=mode)

    def __repr__(self) -> str:
        return (
            f"SparshForceEstimator(device={self.device}, "
            f"ssl_model_size={self._ssl_model_size!r}, img_size={self._img_size})"
        )
