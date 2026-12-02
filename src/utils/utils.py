from typing import Any, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as nnf
import pytorch_lightning as pl
import numpy as np
from timm.models.layers import DropPath, trunc_normal_, to_3tuple
import torch.utils.checkpoint as checkpoint
import monai
from torch.nn.utils import spectral_norm as sn
from torch import Tensor
import matplotlib.pyplot as plt
from PIL import Image
import io




def compute_jacobian_determinant_3d(displacement, spacing=(1.0, 1.0, 1.0)):
    """Return det(I + grad(u)) with shape (B, D, H, W).

    Accept (B, 3, D, H, W) or (3, D, H, W), with displacement
    components ordered D/H/W. Components and derivative spacing must use
    the same units; voxel displacements use spacing=(1, 1, 1).
    The explicit polynomial preserves gradients at singular matrices.
    """
    if displacement.ndim == 4:
        displacement = displacement.unsqueeze(0)
    if displacement.ndim != 5 or displacement.shape[1] != 3:
        raise ValueError("displacement must have shape (B,3,D,H,W) or (3,D,H,W)")
    if any(size < 2 for size in displacement.shape[2:]):
        raise ValueError("each spatial dimension must contain at least two voxels")

    # Rows index displacement components; columns index spatial derivatives.
    a, b, c = torch.gradient(displacement[:, 0], spacing=spacing, dim=(1, 2, 3))
    d, e, f = torch.gradient(displacement[:, 1], spacing=spacing, dim=(1, 2, 3))
    g, h, i = torch.gradient(displacement[:, 2], spacing=spacing, dim=(1, 2, 3))
    a, e, i = a + 1, e + 1, i + 1
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def normalize_to_0_1(volume):
    '''
        Normalize volume to 0-1 range
    '''
    max_val = volume.max()
    min_val = volume.min()
    return (volume - min_val) / (max_val - min_val)
