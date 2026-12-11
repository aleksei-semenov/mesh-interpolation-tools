"""Memory-efficient subdivision weights stored as sparse matrices.

The remapping operator of the package is linear: for every target cell j and source
triangle i, the weight B[j, i] is the area of the children of triangle i whose
centroids fall into cell j. Deposits are S = B q, sampled areas W = B 1. This module
builds B directly as a ``scipy.sparse`` CSR matrix:

- children of all triangles with the same subdivision depth k are generated at once
  from a fixed barycentric template (no Python loop per child);
- child centroids are located in the target (``searchsorted`` on rectilinear axes,
  matplotlib's trapezoid-map ``TriFinder`` for triangulations);
- (cell, triangle) pairs are reduced per chunk of children, so the memory is bounded
  by the chunk size and by the number of non-zeros of B, which does not grow with 4^k.

For the linear and quadratic reconstructions (``mesh_interpolation_tools.reconstruction``)
the module also stores "moment" matrices M^m[j, i] = sum over the children of i in j of
(child area * phi_m(child centroid)), with phi = (dx, dy, dx^2 - C_xx, dx dy - C_xy,
dy^2 - C_yy) relative to the parent centroid and second moment C. The deposit of a
reconstructed field then needs only sparse products, and it is identical to evaluating
the reconstruction at every child centroid, including the per-parent mean correction.

The results equal those of the list-based ``calculate_interpolation_weights`` /
``calculate_tri2tri_weights`` (tests in ``tests/test_weights.py``), at a small
fraction of the time and memory.
"""
import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .reconstruction import RECONSTRUCTIONS, parent_geometry, reconstruct

MAX_K = 6
EPS = 1e-12
CHUNK_SAMPLES = 2_000_000
N_MOMENTS = {'constant': 0, 'linear': 2, 'quadratic': 5}


# ---------------------------------------------------------------- geometry
def child_barycentric(k):
    """Barycentric coordinates (4^k, 3) of the child centroids after k midpoint subdivisions."""
    m = 2 ** k
    s, t = [], []
    for i in range(m):
        for j in range(m - i):
            s.append((3 * i + 1) / (3 * m))            # upward child
            t.append((3 * j + 1) / (3 * m))
            if i + j <= m - 2:                          # downward child
                s.append((3 * i + 2) / (3 * m))
                t.append((3 * j + 2) / (3 * m))
    s, t = np.array(s), np.array(t)
    return np.column_stack([1 - s - t, s, t])


def triangle_areas(V):
    """Areas of triangles V (M, 3, 2), same formula as the package's ``triangle_area``."""
    return 0.5 * np.abs((V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1])
                        - (V[:, 2, 0] - V[:, 0, 0]) * (V[:, 1, 1] - V[:, 0, 1]))


def subdivision_levels(V, target_cell_size, min_k=0, max_k=MAX_K):
    """The package's ``compute_required_subdivisions``, vectorised over triangles V (M, 3, 2).

    k = ceil(log2(d / (0.5 h))) clipped to [min_k, max_k], with d the longest edge and
    h the target cell size; k = min_k when d < 1e-12 or d <= 0.5 h.
    """
    edges = np.stack([V[:, 0] - V[:, 1], V[:, 1] - V[:, 2], V[:, 2] - V[:, 0]], axis=1)
    d = np.sqrt((edges ** 2).sum(-1)).max(axis=1)
    ratio = d / (0.5 * max(target_cell_size, EPS))
    capped = np.minimum(ratio, 2.0 ** max_k)
    lg = np.log2(np.maximum(capped, 1.0))
    near = np.abs(lg - np.round(lg)) < 1e-9          # use math.log2 like the package near powers of 2
    lg[near] = [math.log2(r) for r in capped[near]]
    k = np.clip(np.ceil(lg), min_k, max_k).astype(int)
    return np.where((d < EPS) | (ratio <= 1.0), min_k, k)


# ---------------------------------------------------------------- the weights
@dataclass
class Weights:
    """Sparse remapping weights from a triangular source mesh to a target.

    matrix          : (n_target, n_source) CSR, area of the children of i assigned to j
    moments         : tuple of CSR matrices with the same pattern (empty for 'constant')
    target_areas    : geometric target cell areas (for ``normalization='physical'``)
    target_shape    : shape of the output, (ny, nx) for grids, (n_target,) otherwise
    source_areas    : source triangle areas
    k               : subdivision depth per source triangle
    retained_samples: children of each source triangle that fall inside the target
    nodes, elem     : the source mesh (package convention (2, N), (3, M)), for the reconstruction
    reconstruction  : 'constant', 'linear' or 'quadratic'
    """
    matrix: sp.csr_matrix
    moments: tuple
    target_areas: np.ndarray
    target_shape: tuple
    source_areas: np.ndarray
    k: np.ndarray
    retained_samples: np.ndarray
    nodes: np.ndarray
    elem: np.ndarray
    reconstruction: str = 'constant'

    @property
    def sampled_area(self):
        """W_j: total child area assigned to each target cell."""
        return np.asarray(self.matrix.sum(axis=1)).ravel()

    @property
    def n_samples(self):
        """Number of child samples generated (sum of 4^k)."""
        return int((4 ** self.k.astype(np.int64)).sum())

    @property
    def nbytes(self):
        """Memory of the weight and moment matrices in bytes."""
        return sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
                   for m in (self.matrix,) + tuple(self.moments))

    def deposits(self, elem_values):
        """S_j for element averages (M,) or several fields (M, F)."""
        values = np.asarray(elem_values, float)
        if self.reconstruction == 'constant':
            return self.matrix @ values
        if values.ndim == 2:
            return np.column_stack([self.deposits(values[:, f]) for f in range(values.shape[1])])
        rec = reconstruct(self.nodes, self.elem, values, self.reconstruction)
        n_mom = N_MOMENTS[self.reconstruction]
        coef = rec.coef[:, :n_mom]
        # per-parent mean correction over the retained children (see reconstruction.sample_values)
        colsum_b = np.asarray(self.matrix.sum(axis=0)).ravel()
        colsum_m = np.column_stack([np.asarray(m.sum(axis=0)).ravel() for m in self.moments])
        shift = -np.divide((coef * colsum_m).sum(axis=1), colsum_b,
                           out=np.zeros_like(colsum_b), where=colsum_b > 0)
        S = self.matrix @ (values + shift)
        for m, c in zip(self.moments, coef.T):
            S = S + m @ c
        return S

    def apply(self, elem_values, normalization='sampled', empty=np.nan):
        """Remapped values on the target.

        normalization : 'sampled' divides by the sampled area W (constants are reproduced,
                        sum(q W) equals the source integral); cells without samples get
                        ``empty``. 'physical' divides by the geometric cell area
                        (sum(q A) equals the source integral).
        Several fields (M, F) give an output of shape target_shape + (F,).
        """
        S = self.deposits(elem_values)
        if normalization == 'physical':
            q = S / (self.target_areas if S.ndim == 1 else self.target_areas[:, None])
        elif normalization == 'sampled':
            W = self.sampled_area
            W = W if S.ndim == 1 else W[:, None]
            q = np.divide(S, W, out=np.full_like(S, empty, dtype=float), where=W > 0)
        else:
            raise ValueError("normalization must be 'sampled' or 'physical'")
        return q.reshape(self.target_shape + q.shape[1:])


def _accumulate(V, areas, k, locate, n_target, reconstruction, chunk_samples):
    """Build B and the moment matrices from children of V, chunk by chunk."""
    n = len(V)
    n_mom = N_MOMENTS[reconstruction]
    if n_mom:
        cc, cv = parent_geometry(V)
    rows, cols, data = [], [], []
    retained = np.zeros(n, dtype=np.int64)
    for kk in np.unique(k):
        ids = np.flatnonzero(k == kk)
        lam = child_barycentric(int(kk))
        m = len(lam)
        step = max(1, chunk_samples // m)
        for a in range(0, len(ids), step):
            sel = ids[a:a + step]
            pts = np.einsum('ql,nld->nqd', lam, V[sel]).reshape(-1, 2)
            cell = locate(pts)
            col = np.repeat(sel, m)
            ok = cell >= 0
            cell, col, pts = cell[ok], col[ok], pts[ok]
            sub = (areas[sel] / m)[np.searchsorted(sel, col)]
            values = [sub]
            if n_mom:
                dx = pts[:, 0] - cc[col, 0]
                dy = pts[:, 1] - cc[col, 1]
                phi = [dx, dy]
                if n_mom == 5:
                    phi += [dx * dx - cv[col, 0, 0], dx * dy - cv[col, 0, 1], dy * dy - cv[col, 1, 1]]
                values += [sub * p for p in phi]
            key = cell.astype(np.int64) * n + col
            uk, inv = np.unique(key, return_inverse=True)
            rows.append(uk // n)
            cols.append(uk % n)
            data.append(np.column_stack([np.bincount(inv, weights=v, minlength=len(uk)) for v in values]))
            retained += np.bincount(col, minlength=n)
    rows = np.concatenate(rows) if rows else np.empty(0, np.int64)
    cols = np.concatenate(cols) if cols else np.empty(0, np.int64)
    data = np.concatenate(data) if data else np.empty((0, 1 + n_mom))
    mats = [sp.csr_matrix((data[:, c], (rows, cols)), shape=(n_target, n)) for c in range(1 + n_mom)]
    return mats[0], tuple(mats[1:]), retained


def _prepare(nodes, elem, elem_area, reconstruction):
    if reconstruction not in RECONSTRUCTIONS:
        raise ValueError(f'reconstruction must be one of {RECONSTRUCTIONS}')
    nodes = np.asarray(nodes, float)
    elem = np.asarray(elem)
    V = nodes.T[elem.T]                                     # (M, 3, 2)
    areas = triangle_areas(V) if elem_area is None else np.asarray(elem_area, float)
    return nodes, elem, V, areas


def grid_weights(nodes, elem, grid_x, grid_y, *, k=None, max_k=MAX_K, elem_area=None,
                 reconstruction='constant', chunk_samples=CHUNK_SAMPLES):
    """Sparse weights from a triangular mesh to a rectilinear grid (uniform or not).

    nodes (2, N), elem (3, M): source mesh. grid_x, grid_y: strictly increasing cell
    boundaries. k: None for the package's automatic depth per triangle (as ``tri2reg``),
    or a fixed depth for all triangles. Output rows are ordered j * nx + i.
    """
    nodes, elem, V, areas = _prepare(nodes, elem, elem_area, reconstruction)
    gx, gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
    nx, ny = len(gx) - 1, len(gy) - 1
    if k is None:
        k = subdivision_levels(V, min(np.diff(gx).min(), np.diff(gy).min()), max_k=max_k)
    else:
        k = np.full(len(V), int(k))

    def locate(pts):
        ix = np.searchsorted(gx, pts[:, 0], side='right') - 1
        iy = np.searchsorted(gy, pts[:, 1], side='right') - 1
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        return np.where(ok, iy * nx + ix, -1)

    B, moments, retained = _accumulate(V, areas, k, locate, nx * ny, reconstruction, chunk_samples)
    return Weights(B, moments, np.outer(np.diff(gy), np.diff(gx)).ravel(), (ny, nx), areas, k,
                   retained, nodes, elem, reconstruction)


def triangle_weights(nodes_src, elem_src, nodes_tgt, elem_tgt, *, k=3, elem_area=None,
                     reconstruction='constant', chunk_samples=CHUNK_SAMPLES):
    """Sparse weights from a triangular source mesh to a triangular target mesh.

    Every source triangle is subdivided k times; each child centroid is located in the
    target triangulation (matplotlib TriFinder), as in ``calculate_tri2tri_weights``.
    """
    from matplotlib.tri import Triangulation
    nodes, elem, V, areas = _prepare(nodes_src, elem_src, elem_area, reconstruction)
    nodes_tgt = np.asarray(nodes_tgt, float)
    elem_tgt = np.asarray(elem_tgt)
    finder = Triangulation(nodes_tgt[0], nodes_tgt[1], elem_tgt.T).get_trifinder()

    def locate(pts):
        return np.asarray(finder(pts[:, 0], pts[:, 1]), dtype=np.int64)

    n_t = elem_tgt.shape[1]
    B, moments, retained = _accumulate(V, areas, np.full(len(V), int(k)), locate, n_t,
                                       reconstruction, chunk_samples)
    return Weights(B, moments, triangle_areas(nodes_tgt.T[elem_tgt.T]), (n_t,), areas,
                   np.full(len(V), int(k)), retained, nodes, elem, reconstruction)
