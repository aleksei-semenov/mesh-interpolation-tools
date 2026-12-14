"""Spherical source meshes with HEALPix and longitude-latitude targets.

The weights are built by the core of ``mesh_interpolation_tools.weights`` and returned as
the same ``Weights`` object. Two steps differ from the plane:

- Children. The edges of a spherical triangle are great-circle arcs. The flat triangle
  through its three vertices is subdivided as in the plane, and the child centroids are
  projected radially onto the sphere. This projection maps straight lines to great
  circles, so the projected children tile the spherical triangle without gaps or
  overlaps. The solid angle of a child is proportional to r^-3, with r the distance of
  its flat centroid from the centre of the sphere; these shares are scaled so that the
  children of every triangle sum to its exact spherical area. The remapping therefore
  conserves the integral for any mesh and any subdivision depth.
- Location. Every child centroid is a unit vector whose HEALPix pixel or
  longitude-latitude cell is computed directly. Only points are located, never edges:
  triangles that cross the date line or contain a pole need no special treatment, and no
  pixel boundaries have to be constructed.

Areas are solid angles in steradians (multiply by R^2 for a sphere of radius R). The source
field is constant on every triangle; the linear and quadratic reconstructions exist for
planar meshes only.
"""
import numpy as np

from .weights import (CHUNK_SAMPLES, MAX_K, PARALLEL_DOC, Weights, _accumulate, longest_edges,
                      subdivision_levels)

EDGE_TOL = 1e-6        # degrees: grid boundaries this close to a pole or to a full circle are closed


# ---------------------------------------------------------------- geometry
def lonlat_to_xyz(lon, lat, degrees=True):
    """Unit vectors (3, N) from longitude and latitude, in degrees or (``degrees=False``) radians."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if degrees:
        lon, lat = np.radians(lon), np.radians(lat)
    if not (np.abs(lat) <= np.pi / 2 + 1e-9).all():
        raise ValueError('latitudes must lie within 90 degrees (pi/2) of the equator: '
                         'check the units and the order (lon, lat)')
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def spherical_triangle_areas(V):
    """Solid angles of the spherical triangles with unit vertices V (M, 3, 3).

    tan(area / 2) = |a . (b x c)| / (1 + a.b + b.c + c.a) (Van Oosterom and Strackee, 1983).
    The triple product is evaluated with edge vectors, which avoids the cancellation that
    would otherwise spoil the areas of very small triangles.
    """
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    triple = np.einsum('ij,ij->i', a, np.cross(b - a, c - a))
    cosines = np.einsum('ij,ij->i', a, b) + np.einsum('ij,ij->i', b, c) + np.einsum('ij,ij->i', c, a)
    return 2 * np.arctan2(np.abs(triple), 1 + cosines)


def spherical_children(V, areas, lam):
    """Centroids (n m, 3) and areas (n m,) of the children of spherical triangles V (n, 3, 3).

    The counterpart of ``weights.planar_children``; see the module docstring.
    """
    p = np.einsum('ql,nld->nqd', lam, V)                        # centroids on the flat triangles
    r = np.sqrt(np.einsum('nqd,nqd->nq', p, p))
    share = 1 / (r * r * r)
    share *= (areas / share.sum(axis=1))[:, None]
    return (p / r[..., None]).reshape(-1, 3), share.ravel()


# ---------------------------------------------------------------- targets
def _spread_bits(v):
    """Move bit b of every (non-negative, < 2^32) integer to bit 2 b."""
    for shift, mask in ((16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F),
                        (2, 0x3333333333333333), (1, 0x5555555555555555)):
        v = (v | (v << shift)) & mask
    return v


def healpix_pixels(nside, xyz, nest=False):
    """HEALPix pixel of unit vectors xyz (n, 3), in RING or (``nest=True``) NESTED order.

    In the equal-area projection of Gorski et al. (2005, ApJ 622, 759) all pixels are equal
    squares standing on a corner. The pixel of a point follows from rounding its two
    coordinates along the pixel edges. Same numbering as healpy, which is not needed.
    """
    ns = int(nside)
    if ns != nside or ns < 1 or ns > 2 ** 29:
        raise ValueError('nside must be a positive integer')
    if nest and ns & (ns - 1):
        raise ValueError('nside must be a power of 2 for the NESTED order')
    x, y, z = np.asarray(xyz, float).T
    t = np.arctan2(y, x) * (2 / np.pi)                          # longitude in quarter turns, 0 <= t < 4
    t = np.where(t < 0, t + 4, t)
    t[t >= 4] = 0                                               # -1e-17 + 4 rounds to 4
    # equatorial belt |z| <= 2/3: edges that rise (p) and fall (m) with longitude
    p = (ns * (0.5 + t - 0.75 * z)).astype(np.int64)
    m = (ns * (0.5 + t + 0.75 * z)).astype(np.int64)
    # polar caps: position (a, b) inside quarter q, counted from the pole
    cap = np.flatnonzero(np.abs(z) > 2 / 3)
    q = np.minimum(t[cap].astype(np.int64), 3)
    f = t[cap] - q
    s = ns * np.hypot(x[cap], y[cap]) * np.sqrt(3 / (1 + np.abs(z[cap])))      # ns sqrt(3 (1 - |z|))
    a = np.minimum((f * s).astype(np.int64), ns - 1)
    b = np.minimum(((1 - f) * s).astype(np.int64), ns - 1)
    north = z[cap] > 0
    if nest:
        fp, fm = p // ns, m // ns
        face = np.where(fp == fm, fp | 4, np.where(fp < fm, fp, fm + 8))
        ix, iy = m % ns, ns - 1 - p % ns
        face[cap] = np.where(north, q, q + 8)
        ix[cap] = np.where(north, ns - 1 - b, a)
        iy[cap] = np.where(north, ns - 1 - a, b)
        return face * ns * ns + _spread_bits(ix) + 2 * _spread_bits(iy)
    ring = ns + 1 + p - m                                       # 1 at z = 2/3, 2 ns + 1 at z = -2/3
    pix = 2 * ns * (ns - 1) + (ring - 1) * 4 * ns + (p + m - ns + 1) // 2 % (4 * ns)
    i = a + b + 1                                               # ring counted from the nearer pole
    pix[cap] = np.where(north, 2 * i * (i - 1), 12 * ns * ns - 2 * i * (i + 1)) + q * i + a
    return pix


class HealpixLocator:
    """HEALPix pixel of unit vectors (picklable)."""

    def __init__(self, nside, nest=False):
        healpix_pixels(nside, np.eye(3), nest)                  # validates nside
        self.nside, self.nest = int(nside), bool(nest)
        self.shape = (12 * self.nside ** 2,)

    def __call__(self, pts):
        return healpix_pixels(self.nside, pts, self.nest)

    def areas(self):
        return np.full(self.shape, 4 * np.pi / self.shape[0])

    def cell_width(self, V):
        return np.sqrt(4 * np.pi / self.shape[0])


class LonLatLocator:
    """Cell j * nlon + i of unit vectors in a longitude-latitude grid, -1 outside (picklable).

    grid_lon, grid_lat: strictly increasing cell boundaries in degrees. Longitudes are
    periodic, so 0 ... 360 and -180 ... 180 are equivalent; regional grids are allowed.
    """

    def __init__(self, grid_lon, grid_lat):
        lon, lat = np.array(grid_lon, float), np.array(grid_lat, float)
        for name, axis in (('grid_lon', lon), ('grid_lat', lat)):
            if axis.ndim != 1 or len(axis) < 2 or not (np.diff(axis) > 0).all():
                raise ValueError(f'{name} must hold at least two strictly increasing cell boundaries')
        if lon[-1] - lon[0] > 360 + EDGE_TOL:
            raise ValueError('grid_lon must not span more than 360 degrees')
        if np.abs(lat).max() > 90 + EDGE_TOL:
            raise ValueError('grid_lat must lie between -90 and 90 degrees')
        self.lon, self.lat = lon, np.clip(lat, -90, 90)
        self.shape = (len(lat) - 1, len(lon) - 1)
        # boundaries for the search: longitude relative to the first one, latitude as z.
        # The poles and the seam of a full circle are closed, so rounding loses no point there
        self._dlon, self._z = lon - lon[0], np.sin(np.radians(self.lat))
        if self._dlon[-1] >= 360 - EDGE_TOL:
            self._dlon[-1] = np.inf
        if lat[0] <= -90 + EDGE_TOL:
            self._z[0] = -np.inf
        if lat[-1] >= 90 - EDGE_TOL:
            self._z[-1] = np.inf

    def __call__(self, pts):
        lon = np.mod(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) - self.lon[0], 360)
        i = np.searchsorted(self._dlon, lon, side='right') - 1
        j = np.searchsorted(self._z, pts[:, 2], side='right') - 1
        nlat, nlon = self.shape
        return np.where((i < nlon) & (j >= 0) & (j < nlat), j * nlon + i, -1)

    def areas(self):
        lat, dlon = np.radians(self.lat), np.radians(np.diff(self.lon))
        band = 2 * np.cos((lat[1:] + lat[:-1]) / 2) * np.sin(np.diff(lat) / 2)      # diff(sin(lat))
        return np.outer(band, dlon).ravel()

    def cell_width(self, V):
        """Width (radians) of the narrowest cell that each triangle can touch.

        Meridians converge: a cell is dlon cos(lat) wide. cos(lat) is taken one longest
        edge poleward of the vertices, but not closer to the pole than half a row.
        """
        dlon, dlat = np.radians(np.diff(self.lon).min()), np.radians(np.diff(self.lat).min())
        cos = np.hypot(V[..., 0], V[..., 1]).min(axis=1) - longest_edges(V)
        return np.minimum(dlat, dlon * np.maximum(cos, np.sin(dlat / 2)))


# ---------------------------------------------------------------- the weights
def _sphere_weights(nodes, elem, locate, k, max_k, elem_area, chunk_samples, workers, executor):
    nodes, elem = np.asarray(nodes, float), np.asarray(elem)
    if nodes.ndim != 2 or nodes.shape[0] != 3:
        raise ValueError('nodes of a spherical mesh must be Cartesian coordinates of shape (3, N); '
                         'lonlat_to_xyz converts longitude and latitude')
    if elem.ndim != 2 or elem.shape[0] != 3:
        raise ValueError('elem must have shape (3, M)')
    if elem.min() < 0 or elem.max() >= nodes.shape[1]:
        raise ValueError(f'elem must index the {nodes.shape[1]} nodes from 0 '
                         '(subtract 1 if the mesh file counts from 1)')
    r = np.sqrt((nodes ** 2).sum(axis=0))
    if not ((r > 0) & np.isfinite(r)).all():
        raise ValueError('nodes must be finite and differ from the centre of the sphere')
    nodes = nodes / r
    V = nodes.T[elem.T]                                         # (M, 3, 3)
    areas = spherical_triangle_areas(V) if elem_area is None else np.asarray(elem_area, float)
    if k is None:
        k = subdivision_levels(V, locate.cell_width(V), max_k=max_k)
    else:
        k = np.full(len(V), int(k))
    target_areas = locate.areas()
    B, moments, retained = _accumulate(V, areas, k, locate, len(target_areas), 'constant', chunk_samples,
                                       workers, executor, spherical_children)
    return Weights(B, moments, target_areas, locate.shape, areas, k, retained, nodes, elem)


def healpix_weights(nodes, elem, nside, *, nest=False, k=None, max_k=MAX_K, elem_area=None,
                    chunk_samples=CHUNK_SAMPLES, workers=1, executor='thread'):
    """Sparse weights from a spherical triangular mesh to a HEALPix grid.

    nodes (3, N): Cartesian node coordinates on a sphere of any radius (``lonlat_to_xyz``
    converts longitude and latitude). elem (3, M): node indices, starting at 0.
    nside: resolution of the 12 nside^2 pixels. nest: NESTED instead of RING order, as in
    healpy. k: None for the automatic depth per triangle (children at most half a pixel
    wide, k <= max_k), or a fixed depth for all triangles. elem_area: source areas in
    steradians, if not the exact spherical areas.
    """
    return _sphere_weights(nodes, elem, HealpixLocator(nside, nest), k, max_k, elem_area,
                           chunk_samples, workers, executor)


def lonlat_weights(nodes, elem, grid_lon, grid_lat, *, k=None, max_k=MAX_K, elem_area=None,
                   chunk_samples=CHUNK_SAMPLES, workers=1, executor='thread'):
    """Sparse weights from a spherical triangular mesh to a longitude-latitude grid.

    grid_lon, grid_lat: strictly increasing cell boundaries in degrees, global or regional;
    the output has shape (nlat, nlon) and the cell areas are exact on the sphere. nodes,
    elem, k, max_k and elem_area as in ``healpix_weights``. The automatic depth follows the
    local cell width, so k grows towards the poles; where max_k limits it, narrow cells
    next to a pole can stay without samples (``Weights.sampled_area`` is 0 there).
    """
    return _sphere_weights(nodes, elem, LonLatLocator(grid_lon, grid_lat), k, max_k, elem_area,
                           chunk_samples, workers, executor)


for _f in (healpix_weights, lonlat_weights):
    if _f.__doc__:                                   # None under python -OO
        _f.__doc__ += PARALLEL_DOC
