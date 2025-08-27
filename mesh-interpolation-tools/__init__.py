"""
meshinterp package

Tools for conservative interpolation between triangular meshes and structured grids.
"""

from .geometry import triangle_area, subdivide_triangle_iterative
from .utils import _prepare_axis, compute_required_subdivisions
from .interpolation import adaptive_conservative_interpolation

__all__ = [
    "triangle_area",
    "subdivide_triangle_iterative",
    "_prepare_axis",
    "compute_required_subdivisions",
    "adaptive_conservative_interpolation",
]
