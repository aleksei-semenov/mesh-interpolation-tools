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

Spherical meshes (``mesh_interpolation_tools.sphere``) use the same core. Only the two
geometric steps are exchanged: the generation of the children (``planar_children`` here,
``spherical_children`` there) and their location in the target.

For the linear and quadratic reconstructions (``mesh_interpolation_tools.reconstruction``)
the module also stores "moment" matrices M^m[j, i] = sum over the children of i in j of
(child area * phi_m(child centroid)), with phi = (dx, dy, dx^2 - C_xx, dx dy - C_xy,
dy^2 - C_yy) relative to the parent centroid and second moment C. The deposit of a
reconstructed field then needs only sparse products, and it is identical to evaluating
the reconstruction at every child centroid, including the per-parent mean correction.
Because the least-squares coefficients are linear in the field (c_m = G_m v, see
``reconstruction.reconstruction_operator``), ``Weights.operator`` folds everything into
one sparse remapping matrix R; every field then costs one sparse product.

The results equal those of the list-based ``calculate_interpolation_weights`` /
``calculate_tri2tri_weights`` (tests in ``tests/test_weights.py``), at a small
fraction of the time and memory.

Parallel execution (``workers``, ``executor``): the source triangles are split into
contiguous patches of about equal sample count, processed by a thread or process pool.
Every entry B[j, i] belongs to one source triangle i, whose children are always
reduced together, so the patches are joined by concatenation and the matrices are
bit-identical for any number of workers. The heavy NumPy operations (sorting,
searching, element-wise arithmetic) release the GIL, so threads run them concurrently;
the peak memory grows by about one chunk per worker. Applying the weights is one sparse
product of a few milliseconds, limited by memory bandwidth; it is not threaded (row
blocks in threads gained at most 1.7x in our measurements and were slower for single
fields). Many fields are remapped at once by passing an (M, F) array.
"""
import math
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .reconstruction import RECONSTRUCTIONS, parent_geometry, reconstruction_operator

MAX_K = 6
EPS = 1e-12
CHUNK_SAMPLES = 250_000                 # children per chunk (cache-sized: faster and smaller than 2 M)
N_MOMENTS = {'constant': 0, 'linear': 2, 'quadratic': 5}
EXECUTORS = ('thread', 'process')


def resolve_workers(workers):
    """Number of workers: None or 1 is serial, -1 all logical CPUs, n > 1 gives n."""
    if workers is None:
        return 1
    workers = int(workers)
    if workers == -1:
        return os.cpu_count() or 1
    if workers < 1:
        raise ValueError('workers must be None, -1 or a positive integer')
    return workers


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


def planar_children(V, areas, lam):
    """Centroids (n m, 2) and areas (n m,) of the children of planar triangles V (n, 3, 2).

    lam: the (m, 3) template of ``child_barycentric``. All children of a triangle have
    the same area.
    """
    m = len(lam)
    return np.einsum('ql,nld->nqd', lam, V).reshape(-1, 2), np.repeat(areas / m, m)


def longest_edges(V):
    """Longest edge of every triangle V (M, 3, d), d = 2 or 3."""
    edges = np.stack([V[:, 0] - V[:, 1], V[:, 1] - V[:, 2], V[:, 2] - V[:, 0]], axis=1)
    return np.sqrt((edges ** 2).sum(-1)).max(axis=1)


def subdivision_levels(V, target_cell_size, min_k=0, max_k=MAX_K):
    """The package's ``compute_required_subdivisions``, vectorised over triangles V (M, 3, d).

    k = ceil(log2(d / (0.5 h))) clipped to [min_k, max_k], with d the longest edge and
    h the target cell size (one value, or one per triangle); k = min_k when d < 1e-12 or
    d <= 0.5 h.
    """
    d = longest_edges(V)
    ratio = d / (0.5 * np.maximum(target_cell_size, EPS))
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
    nodes, elem     : the source mesh (package convention (2, N), (3, M)), for the reconstruction;
                      spherical meshes: unit vectors (3, N), and all areas in steradians
    reconstruction  : 'constant', 'linear' or 'quadratic'

    ``operator()`` gives the remapping matrix R with S = R q (built once, cached).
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
    _operator: object = field(default=None, repr=False, compare=False)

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

    def operator(self):
        """Remapping matrix R (n_target, n_source) with deposits S = R q, built once.

        'constant': R = B. Otherwise, with the reconstruction operators G_m and the
        moment matrices M^m,
            R = B + sum_m (M^m - B diag(colsum M^m / colsum B)) G_m,
        where the diagonal term is the per-parent mean correction over the retained
        children (0 for parents without retained children).
        """
        if self._operator is None:
            if self.reconstruction == 'constant':
                self._operator = self.matrix
            else:
                G = reconstruction_operator(self.nodes, self.elem, self.reconstruction)
                colsum_b = np.asarray(self.matrix.sum(axis=0)).ravel()
                inv_b = np.divide(1.0, colsum_b, out=np.zeros_like(colsum_b), where=colsum_b > 0)
                R = self.matrix.copy()
                for m, g in zip(self.moments, G):
                    colsum_m = np.asarray(m.sum(axis=0)).ravel()
                    R = R + (m - self.matrix @ sp.diags(colsum_m * inv_b)) @ g
                self._operator = R.tocsr()
        return self._operator

    def deposits(self, elem_values):
        """S_j for element averages (M,) or several fields (M, F): one sparse product."""
        return self.operator() @ np.asarray(elem_values, float)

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


class GridLocator:
    """Cell index iy * nx + ix of points in a rectilinear grid, -1 outside (picklable)."""

    def __init__(self, gx, gy):
        self.gx, self.gy = gx, gy
        self.nx, self.ny = len(gx) - 1, len(gy) - 1

    def __call__(self, pts):
        ix = np.searchsorted(self.gx, pts[:, 0], side='right') - 1
        iy = np.searchsorted(self.gy, pts[:, 1], side='right') - 1
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.where(ok, iy * self.nx + ix, -1)


class TriangulationLocator:
    """Triangle index of points in a triangulation (matplotlib TriFinder), -1 outside.

    Picklable for the process executor: the TriFinder is not pickled but rebuilt.
    """

    def __init__(self, nodes, elem):
        self.nodes, self.elem = nodes, elem
        self._build()

    def _build(self):
        from matplotlib.tri import Triangulation
        self._finder = Triangulation(self.nodes[0], self.nodes[1], self.elem.T).get_trifinder()

    def __getstate__(self):
        return {'nodes': self.nodes, 'elem': self.elem}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._build()

    def __call__(self, pts):
        return np.asarray(self._finder(pts[:, 0], pts[:, 1]), dtype=np.int64)


def _patches(k, n):
    """Split triangles 0..len(k)-1 into at most n contiguous ranges of about equal sample count."""
    if len(k) == 0 or n <= 1:
        return [(0, len(k))]
    cost = np.cumsum(4.0 ** np.asarray(k))
    inner = np.searchsorted(cost, cost[-1] * np.arange(1, n) / n) + 1
    cuts = np.unique(np.clip(np.concatenate([[0], inner, [len(k)]]), 0, len(k)))
    return list(zip(cuts[:-1].tolist(), cuts[1:].tolist()))


def _accumulate(V, areas, k, locate, n_target, reconstruction, chunk_samples, workers=1,
                executor='thread', children=planar_children):
    """Build B and the moment matrices from the children of V, patch by patch.

    children(V, areas, lam) returns the child centroids and child areas of a chunk of
    triangles; locate(points) returns the target cell of every point, -1 outside.
    The triangles are split into ``workers`` contiguous patches of about equal sample
    count. All children of a triangle are reduced in one chunk of one patch, so B, the
    moments and the retained counts are bit-identical for every number of workers and
    both executors; the patches are joined by concatenation.
    """
    if executor not in EXECUTORS:
        raise ValueError(f'executor must be one of {EXECUTORS}')
    n, n_mom = len(V), N_MOMENTS[reconstruction]
    patches = _patches(k, resolve_workers(workers))
    args = [(V[a:b], areas[a:b], k[a:b], locate, n_target, reconstruction, chunk_samples, children)
            for a, b in patches]
    if len(patches) == 1:
        parts = [_accumulate_patch(*args[0])]
    else:
        pool = ThreadPoolExecutor if executor == 'thread' else ProcessPoolExecutor
        with pool(len(patches)) as ex:
            futures = [ex.submit(_accumulate_patch, *arg) for arg in args]
            parts = [f.result() for f in futures]
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] + a for p, (a, _) in zip(parts, patches)])
    data = np.concatenate([p[2] for p in parts])
    retained = np.concatenate([p[3] for p in parts])
    mats = [sp.csr_matrix((data[:, c], (rows, cols)), shape=(n_target, n)) for c in range(1 + n_mom)]
    return mats[0], tuple(mats[1:]), retained


def _accumulate_patch(V, areas, k, locate, n_target, reconstruction, chunk_samples, children):
    """Triplets (rows, local cols, data) and retained counts of the children of V, by chunks."""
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
            pts, sub = children(V[sel], areas[sel], lam)
            cell = locate(pts)
            col = np.repeat(sel, m)
            ok = cell >= 0
            cell, col, pts, sub = cell[ok], col[ok], pts[ok], sub[ok]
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
    return rows, cols, data, retained


def _prepare(nodes, elem, elem_area, reconstruction):
    if reconstruction not in RECONSTRUCTIONS:
        raise ValueError(f'reconstruction must be one of {RECONSTRUCTIONS}')
    nodes = np.asarray(nodes, float)
    elem = np.asarray(elem)
    V = nodes.T[elem.T]                                     # (M, 3, 2)
    areas = triangle_areas(V) if elem_area is None else np.asarray(elem_area, float)
    return nodes, elem, V, areas


PARALLEL_DOC = """
    workers  : None or 1 serial, -1 all logical CPUs, n > 1 that many workers; the
               result is bit-identical for every value.
    executor : 'thread' (default; no ``if __name__ == "__main__":`` guard needed) or
               'process' (separate processes, not limited by the GIL; scripts need the
               guard on Windows and macOS)."""


def grid_weights(nodes, elem, grid_x, grid_y, *, k=None, max_k=MAX_K, elem_area=None,
                 reconstruction='constant', chunk_samples=CHUNK_SAMPLES, workers=1,
                 executor='thread'):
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
    B, moments, retained = _accumulate(V, areas, k, GridLocator(gx, gy), nx * ny, reconstruction,
                                       chunk_samples, workers, executor)
    return Weights(B, moments, np.outer(np.diff(gy), np.diff(gx)).ravel(), (ny, nx), areas, k,
                   retained, nodes, elem, reconstruction)


def triangle_weights(nodes_src, elem_src, nodes_tgt, elem_tgt, *, k=3, elem_area=None,
                     reconstruction='constant', chunk_samples=CHUNK_SAMPLES, workers=1,
                     executor='thread'):
    """Sparse weights from a triangular source mesh to a triangular target mesh.

    Every source triangle is subdivided k times; each child centroid is located in the
    target triangulation (matplotlib TriFinder), as in ``calculate_tri2tri_weights``.
    """
    nodes, elem, V, areas = _prepare(nodes_src, elem_src, elem_area, reconstruction)
    nodes_tgt = np.asarray(nodes_tgt, float)
    elem_tgt = np.asarray(elem_tgt)
    n_t = elem_tgt.shape[1]
    k = np.full(len(V), int(k))
    B, moments, retained = _accumulate(V, areas, k, TriangulationLocator(nodes_tgt, elem_tgt), n_t,
                                       reconstruction, chunk_samples, workers, executor)
    return Weights(B, moments, triangle_areas(nodes_tgt.T[elem_tgt.T]), (n_t,), areas, k,
                   retained, nodes, elem, reconstruction)


for _f in (grid_weights, triangle_weights):
    if _f.__doc__:                                   # None under python -OO
        _f.__doc__ += PARALLEL_DOC
