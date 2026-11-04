"""Training objectives and regularizers.

Author : Florian Scalvini
"""

from .losses import Grad3d, NonDetJacobianPenalty

__all__ = ["Grad3d", "NonDetJacobianPenalty"]
