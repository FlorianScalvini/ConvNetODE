"""Image and intensity helpers.

Author : Florian Scalvini
"""

import torch


def normalize_to_0_1(volume: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a tensor to the [0, 1] range."""
    min_val = volume.min()
    max_val = volume.max()
    return (volume - min_val) / (max_val - min_val)
