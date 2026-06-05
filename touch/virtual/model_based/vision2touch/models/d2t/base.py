from abc import abstractmethod

import torch
import torch.nn as nn


class D2TModel(nn.Module):
    """Base class for Depth-to-Touch image translation models.

    Subclasses receive a depth input and produce a predicted tactile RGB image.
    Input:  [B, C, H, W] float in [0, 1]
    Output: [B, 3, H, W] float in [0, 1]
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
