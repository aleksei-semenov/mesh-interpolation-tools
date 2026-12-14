"""Memory-efficient subdivision weights stored as sparse matrices.

The remapping operator of the package is linear: for every target cell j and source
triangle i, the weight B[j, i] is the area of the children of triangle i whose
centroids fall into cell j. Deposits are S = B q, sampled areas W = B 1. This module
builds B directly as a ``scipy.sparse`` CSR matrix:

- children of all triangles with the same subdivision depth k are generated at once
  from a fixed barycentric template (no Python loop per child);
- child centroids are located in the target (``searchsorted`` on rectilinear axes,
  matplotlib's trapezoid-map ``TriFinder`` for triangulations);
- the children are processed in chunks; within a chunk the children of every triangle
  are sorted by cell and summed, which gives B column by column. The memory is bounded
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
the peak memory grows by about one chunk per worker. The gain of threads is limited by
the memory bandwidth and by the short steps in between that hold the GIL. Applying the
weights is one sparse product; it is not threaded (row blocks in threads gained at most
2x in our measurements and were slower for small meshes). Many fields are remapped at
once by passing an (M, F) array.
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
CHUNK_SAMPLES = 120_000                 # children per chunk: fast with one worker and with threads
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


def child_points(V, lam):
    """Child centroids of triangles V (n, 3, d) on their flat triangles, as coordinates (d, n, m).

    lam: the (m, 3) template of ``child_barycentric``. The sum over the three corners is
    written out, because ``np.einsum`` takes five to ten times longer for it.
    """
    p = np.empty((V.shape[2], len(V), len(lam)))
    for c, x in enumerate(p):
        np.multiply(V[:, 0, c, None], lam[:, 0], out=x)
        x += V[:, 1, c, None] * lam[:, 1]
        x += V[:, 2, c, None] * lam[:, 2]
    return p


def planar_children(V, areas, lam):
    """Centroids (n m, 2) and areas (n m,) of the children of planar triangles V (n, 3, 2).

    All children of a triangle have the same area.
    """
    m = len(lam)
    return child_points(V, lam).reshape(2, -1).T, np.repeat(areas / m, m)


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
    _sampled: object = field(default=None, repr=False, compare=False)

    def _sampled_area(self):
        """Sampled area and the cells without samples, computed once: summing the rows of B
        takes several times as long as applying it to a field."""
        if self._sampled is None:
            W = np.asarray(self.matrix.sum(axis=1)).ravel()
            self._sampled = W, np.flatnonzero(~(W > 0))
        return self._sampled

    @property
    def sampled_area(self):
        """W_j: total child area assigned to each target cell."""
        return self._sampled_area()[0].copy()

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
        if normalization == 'physical':
            area, unsampled = self.target_areas, None
        elif normalization == 'sampled':
            area, unsampled = self._sampled_area()
        else:
            raise ValueError("normalization must be 'sampled' or 'physical'")
        q = self.deposits(elem_values)                      # a new array, so it is divided in place
        with np.errstate(invalid='ignore'):                 # 0 / 0 in cells without samples
            q /= area if q.ndim == 1 else area[:, None]
        if unsampled is not None:
            q[unsampled] = empty
        return q.reshape(self.target_shape + q.shape[1:])


class GridLocator:
    """Cell index iy * nx + ix of points in a rectilinear grid, -1 outside (picklable)."""

    def __init__(self, gx, gy):
        self.gx, self.gy = gx, gy
        self.nx, self.ny = len(gx) - 1, len(gy) - 1
        self.shape = (self.ny, self.nx)

    def __call__(self, pts):
        ix = np.searchsorted(self.gx, pts[:, 0], side='right') - 1
        iy = np.searchsorted(self.gy, pts[:, 1], side='right') - 1
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.where(ok, iy * self.nx + ix, -1)

    def areas(self):
        return np.outer(np.diff(self.gy), np.diff(self.gx)).ravel()

    def cell_width(self, V):
        return min(np.diff(self.gx).min(), np.diff(self.gy).min())


class TriangulationLocator:
    """Triangle index of points in a triangulation (matplotlib TriFinder), -1 outside.

    Picklable for the process executor: the TriFinder is not pickled but rebuilt.
    """

    def __init__(self, nodes, elem):
        self.nodes, self.elem = nodes, elem
        self.shape = (elem.shape[1],)
        self._build()

    def _build(self):
        from matplotlib.tri import Triangulation
        self._finder = Triangulation(self.nodes[0], self.nodes[1], self.elem.T).get_trifinder()

    def __getstate__(self):
        return {'nodes': self.nodes, 'elem': self.elem, 'shape': self.shape}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._build()

    def __call__(self, pts):
        return np.asarray(self._finder(pts[:, 0], pts[:, 1]), dtype=np.int64)

    def areas(self):
        return triangle_areas(self.nodes.T[self.elem.T])


def _patches(k, n):
    """Split triangles 0..len(k)-1 into at most n contiguous ranges of about equal sample count."""
    if len(k) == 0 or n <= 1:
        return [(0, len(k))]
    cost = np.cumsum(4.0 ** np.asarray(k))
    inner = np.searchsorted(cost, cost[-1] * np.arange(1, n) / n) + 1
    cuts = np.unique(np.clip(np.concatenate([[0], inner, [len(k)]]), 0, len(k)))
    return list(zip(cuts[:-1].tolist(), cuts[1:].tolist()))


def _by_blocks(fn, nodes, elem, size=100_000):
    """fn(V) of all triangles V (M, 3, d), evaluated block by block.

    The corner coordinates of the whole mesh (48 or 72 bytes per triangle) never exist at once.
    """
    return np.concatenate([fn(nodes.T[elem.T[a:a + size]]) for a in range(0, max(elem.shape[1], 1), size)])


def _submesh(nodes, elem):
    """The given triangles with only the nodes they use: what a separate process receives."""
    used, local = np.unique(elem, return_inverse=True)
    return nodes[:, used], local.reshape(elem.shape)


def _accumulate(nodes, elem, areas, k, locate, n_target, reconstruction, chunk_samples, workers=1,
                executor='thread', children=planar_children):
    """Build B and the moment matrices from the children of all triangles, patch by patch.

    children(V, areas, lam) returns the child centroids and child areas of a chunk of
    triangles; locate(points) returns the target cell of every point, -1 outside.
    The triangles are split into ``workers`` contiguous patches of about equal sample
    count. All children of a triangle are reduced in one chunk of one patch, so B, the
    moments and the retained counts are bit-identical for every number of workers and
    both executors. The patches return compressed columns, which are joined and turned
    into CSR: at most about 28 bytes per non-zero and matrix exist at the same time, 12 remain.
    """
    if executor not in EXECUTORS:
        raise ValueError(f'executor must be one of {EXECUTORS}')
    index = np.int32 if n_target <= np.iinfo(np.int32).max else np.int64
    patches = _patches(k, resolve_workers(workers))
    separate = executor == 'process' and len(patches) > 1
    args = []
    for a, b in patches:
        mesh = _submesh(nodes, elem[:, a:b]) if separate else (nodes, elem[:, a:b])
        args.append((*mesh, areas[a:b], k[a:b], locate, index, reconstruction, chunk_samples, children))
    if len(patches) == 1:
        parts = [_accumulate_patch(*args[0])]
    else:
        with (ProcessPoolExecutor if separate else ThreadPoolExecutor)(len(patches)) as ex:
            futures = [ex.submit(_accumulate_patch, *arg) for arg in args]
            parts = [f.result() for f in futures]
        del futures
    del args
    counts, retained, cells, sums = (np.concatenate(p, axis=-1) for p in zip(*parts))
    del parts
    if cells.max(initial=0) >= n_target:                    # scipy does not check this and would crash
        raise ValueError('locate returned a cell outside the target')
    indptr = np.concatenate([[0], np.cumsum(counts)])
    mats = [sp.csc_matrix((v, cells, indptr), shape=(n_target, elem.shape[1])).tocsr() for v in sums]
    return mats[0], tuple(mats[1:]), retained


def _accumulate_patch(nodes, elem, areas, k, locate, index, reconstruction, chunk_samples, children):
    """Compressed columns of one patch: entries and retained children per triangle, then, ordered
    by triangle and cell, the cells (nnz,) and the sums (1 + number of moments, nnz)."""
    n, n_mom = elem.shape[1], N_MOMENTS[reconstruction]
    counts, retained = np.zeros(n, np.int64), np.zeros(n, np.int64)
    chunks = []
    for kk in np.unique(k).tolist():
        ids = np.flatnonzero(k == kk)
        lam = child_barycentric(kk)
        m = len(lam)
        step = max(1, chunk_samples // m)
        for a in range(0, len(ids), step):
            sel = ids[a:a + step]
            V = nodes.T[elem.T[sel]]
            pts, sub = children(V, areas[sel], lam)
            values = [sub]
            if n_mom:
                cc, cv = parent_geometry(V)
                dx, dy = (pts[:, c].reshape(-1, m) - cc[:, c, None] for c in (0, 1))
                phi = [dx, dy]
                if n_mom == 5:
                    phi += [dx * dx - cv[:, 0, 0, None], dx * dy - cv[:, 0, 1, None], dy * dy - cv[:, 1, 1, None]]
                values += [sub * p.ravel() for p in phi]
            counts[sel], retained[sel], cells, sums = _entries(locate(pts).reshape(-1, m), kk, values)
            chunks.append((sel, cells.astype(index), sums))
    start = np.concatenate([[0], np.cumsum(counts)])
    cells, sums = np.empty(start[-1], index), np.empty((1 + n_mom, start[-1]))
    while chunks:                                           # copied and released one by one
        sel, c, v = chunks.pop()
        at = slice(start[sel[0]], start[sel[0]] + len(c))
        if sel[-1] - sel[0] >= len(sel):                    # triangles of another depth in between
            number = counts[sel]
            at = np.repeat(start[sel] - np.cumsum(number) + number, number) + np.arange(len(c))
        cells[at], sums[:, at] = c, v
    return counts, retained, cells, sums


def _entries(cell, k, values):
    """Sum values over the children of every triangle that share a target cell.

    cell (n, 4^k): target cell of every child, -1 outside; values: arrays (n 4^k,).
    Returns the number of entries and of retained children per triangle and, ordered by
    triangle and cell, the cells (nnz,) and the sums (len(values), nnz).
    """
    n, m = cell.shape
    # Every row is sorted on its own. The child number in the low 2 k bits keeps the children
    # of a cell in order, so a sum is evaluated in the same order for every chunk size
    key = np.sort((cell << 2 * k) | np.arange(m), axis=1)
    cell, child = key >> 2 * k, (key & (m - 1)) + m * np.arange(n)[:, None]
    inside = cell >= 0
    first = inside.copy()
    first[:, 1:] &= cell[:, 1:] != cell[:, :-1]
    entry = np.cumsum(first) - 1
    if not inside.all():
        entry, child = entry[inside.ravel()], child[inside]
    cells = cell[first]
    sums = [np.bincount(entry, weights=v[child.ravel()], minlength=len(cells)) for v in values]
    return first.sum(axis=1), inside.sum(axis=1), cells, np.stack(sums)


def _build(nodes, elem, locate, k, max_k, elem_area, reconstruction, chunk_samples, workers, executor,
           area=triangle_areas, children=planar_children):
    """``Weights`` from the triangles (nodes, elem) to the target of ``locate``.

    locate provides the cell of a point, ``shape``, ``areas()`` and, for the automatic
    depth, ``cell_width(V)``; area and children describe the geometry of the source mesh.
    """
    if reconstruction not in RECONSTRUCTIONS:
        raise ValueError(f'reconstruction must be one of {RECONSTRUCTIONS}')
    areas = _by_blocks(area, nodes, elem) if elem_area is None else np.asarray(elem_area, float)
    if k is None:
        k = _by_blocks(lambda V: subdivision_levels(V, locate.cell_width(V), max_k=max_k), nodes, elem)
    else:
        k = np.broadcast_to(int(k), elem.shape[1])          # one number, no array in memory
    target_areas = locate.areas()
    B, moments, retained = _accumulate(nodes, elem, areas, k, locate, len(target_areas), reconstruction,
                                       chunk_samples, workers, executor, children)
    return Weights(B, moments, target_areas, locate.shape, areas, k, retained, nodes, elem, reconstruction)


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
    locate = GridLocator(np.asarray(grid_x, float), np.asarray(grid_y, float))
    return _build(np.asarray(nodes, float), np.asarray(elem), locate, k, max_k, elem_area, reconstruction,
                  chunk_samples, workers, executor)


def triangle_weights(nodes_src, elem_src, nodes_tgt, elem_tgt, *, k=3, elem_area=None,
                     reconstruction='constant', chunk_samples=CHUNK_SAMPLES, workers=1,
                     executor='thread'):
    """Sparse weights from a triangular source mesh to a triangular target mesh.

    Every source triangle is subdivided k times; each child centroid is located in the
    target triangulation (matplotlib TriFinder), as in ``calculate_tri2tri_weights``.
    """
    locate = TriangulationLocator(np.asarray(nodes_tgt, float), np.asarray(elem_tgt))
    return _build(np.asarray(nodes_src, float), np.asarray(elem_src), locate, int(k), MAX_K, elem_area,
                  reconstruction, chunk_samples, workers, executor)


for _f in (grid_weights, triangle_weights):
    if _f.__doc__:                                   # None under python -OO
        _f.__doc__ += PARALLEL_DOC
