"""Conservative interpolation between triangular meshes, structured grids and HEALPix."""

from importlib.metadata import PackageNotFoundError, version as _version

from .tri2reg import tri2reg
from .tri2arb import tri2arb
from .tri2tri import conservative_interp_tri2tri
from .tri2healpix import conservative_interp_spherical_tri2healpix
from .weights import Weights, grid_weights, triangle_weights
from .sphere import healpix_weights, lonlat_to_xyz, lonlat_weights

try:
    __version__ = _version("mesh-interpolation-tools")
except PackageNotFoundError:  # running from a source checkout without install
    __version__ = "0.0.0"

__all__ = [
    "tri2reg",
    "tri2arb",
    "conservative_interp_tri2tri",
    "conservative_interp_spherical_tri2healpix",
    "Weights",
    "grid_weights",
    "triangle_weights",
    "healpix_weights",
    "lonlat_weights",
    "lonlat_to_xyz",
    "__version__",
]
