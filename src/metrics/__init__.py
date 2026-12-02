"""Segmentation metrics for binary 2-D and 3-D masks."""

try:
    from .cldice import cldice
except ImportError:          # cldice needs metrics/_surface.py, absent from this code base
    cldice = None

__all__ = [
    "cldice",
]
