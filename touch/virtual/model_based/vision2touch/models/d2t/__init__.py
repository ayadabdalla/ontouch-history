from typing import Dict, Type

from touch.virtual.model_based.vision2touch.models.d2t.base import D2TModel
from touch.virtual.model_based.vision2touch.models.d2t.unet import UNet

ARCH_REGISTRY: Dict[str, Type[D2TModel]] = {
    "unet": UNet,
}

__all__ = ["D2TModel", "UNet", "ARCH_REGISTRY"]
