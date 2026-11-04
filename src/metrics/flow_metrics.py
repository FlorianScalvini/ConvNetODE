"""Metrics that summarize deformation-field regularity.

Author : Florian Scalvini
"""

import numpy as np


def masked_negative_jacobian_stats(
    determinant: np.ndarray, brain_mask: np.ndarray
) -> tuple[int, int, float]:
    """Return non-positive Jacobian count, masked voxel count, and percentage."""
    determinant = np.asarray(determinant)
    brain_mask = np.asarray(brain_mask, dtype=bool)
    if determinant.shape != brain_mask.shape:
        raise ValueError("Jacobian and brain mask must have identical shapes")
    if not np.isfinite(determinant[brain_mask]).all():
        raise ValueError("Non-finite Jacobian determinants inside the brain mask")
    total = int(np.count_nonzero(brain_mask))
    negative = int(np.count_nonzero((determinant <= 0) & brain_mask))
    return negative, total, 100.0 * negative / total if total else float("nan")
