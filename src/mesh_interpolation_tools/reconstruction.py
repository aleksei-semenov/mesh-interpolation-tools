"""Mean-preserving sub-element reconstructions on planar triangles.

The remapping functions deposit the source field at child-triangle centroids.
With ``reconstruction='constant'`` (default) every child carries its parent's
element average. With ``'linear'`` or ``'quadratic'`` the parent is represented
by a polynomial that is fitted to neighbouring element averages and evaluated at
the child centroid:

    q_i(x) = qbar_i + g_i . xi + 1/2 H_i : (xi xi^T - C_i),   xi = x - x_i^c,

where x_i^c is the triangle centroid and C_i its second-moment (covariance) matrix.
Every basis function has zero mean over the triangle, so the reconstruction
preserves the element average exactly, and remapping remains conservative.

Coefficients come from an unweighted least-squares fit to the averages of the
vertex-neighbour stencil (all triangles sharing a vertex), expanded ring by ring
(up to three times) until it has at least ``max(2 d, d + 3)`` members, where d is
the number of coefficients (2 for linear, 5 for quadratic). The fit matches the
neighbours' *averages* of the basis, including their second moments. A
rank-deficient or ill-conditioned fit raises an error instead of falling back
silently to a lower order. No limiter is applied: linear and quadratic
reconstructions may create new extrema near discontinuities.

The fit depends only on the mesh geometry: the coefficients are linear in the
element averages, c_m = G_m v. ``reconstruction_operator`` builds the sparse
matrices G_m once (stencils from sparse adjacency products, pseudo-inverses from a
batched SVD, no Python loop over triangles); ``reconstruct`` applies them, and
``weights.Weights.operator`` folds them into one remapping matrix.

When the reconstruction is sampled at the child centroids (``sample_values``),
the samples of each parent are shifted by a constant so that their mean equals
the element average. The centroid rule is exact for linear functions, so this
changes the linear reconstruction only by roundoff. For the quadratic it replaces
the continuous second moment C_i by its centroid-sampled counterpart and keeps
the remapping exactly conservative. If some children of a parent fall outside
the target, the shift uses the retained children only. Then the deposited
quantity equals the element average times the retained area, as for the
constant reconstruction.
"""
from collections import namedtuple

import numpy as np
import scipy.sparse as sp

RECONSTRUCTIONS = ('constant', 'linear', 'quadratic')
DIMS = {'constant': 0, 'linear': 2, 'quadratic': 5}
MAX_EXPANSIONS = 3
RCOND_MIN = 1e-12          # smallest accepted s_min / s_max of a fit

Reconstruction = namedtuple('Reconstruction', 'order values centroids moments coef')


def element_values_from_nodes(field_at_nodes, elem):
    """Element averages as the mean of the three nodal values (package convention).

    ``elem`` has shape (3, M).
    """
    return np.asarray(field_at_nodes, float)[np.asarray(elem)].mean(axis=0)


def parent_geometry(triangles):
    """Centroids (M, 2) and second-moment (covariance) matrices (M, 2, 2) of triangles (M, 3, 2).

    Shared by the reconstruction and by the sparse weights (``weights.py``), so that
    both use bit-identical values.
    """
    cc = triangles.mean(axis=1)
    d = triangles - cc[:, None, :]
    return cc, np.einsum('mni,mnj->mij', d, d) / 12      # uniform-triangle covariance


def _check(order):
    if order not in RECONSTRUCTIONS:
        raise ValueError(f"reconstruction must be one of {RECONSTRUCTIONS}, got {order!r}")


def _offdiag_pattern(A, diag_cols=None):
    """0/1 CSR pattern of A without the 'diagonal' entries (row r, column diag_cols[r])."""
    A = sp.coo_matrix(A)
    cols = np.arange(A.shape[0]) if diag_cols is None else diag_cols
    keep = A.col != cols[A.row]
    P = sp.csr_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), shape=A.shape)
    P.sum_duplicates()
    P.data[:] = 1.0
    P.sort_indices()
    return P


def stencils(elem, n_nodes, order):
    """Fit stencil of every element as a 0/1 CSR matrix (M, M) with sorted indices.

    Row i holds the vertex neighbours of i; rows with fewer than ``max(2 d, d + 3)``
    members are expanded by one ring at a time (at most three times), exactly as the
    breadth-first search of the original per-element loop.
    """
    tri = np.asarray(elem).T
    m = len(tri)
    dim = DIMS[order]
    need = max(2 * dim, dim + 3)
    E = sp.csr_matrix((np.ones(3 * m), (np.repeat(np.arange(m), 3), tri.ravel())), shape=(m, n_nodes))
    N1 = _offdiag_pattern(E @ E.T)
    counts = np.diff(N1.indptr)
    todo = np.flatnonzero(counts < need)
    base = N1.tocoo()
    keep = counts[base.row] >= need
    rows, cols = [base.row[keep]], [base.col[keep]]
    P = N1[todo]
    for it in range(MAX_EXPANSIONS):
        if len(todo) == 0:
            break
        P = _offdiag_pattern(P + P @ N1, diag_cols=todo)
        cnt = np.diff(P.indptr)
        done = (cnt >= need) | (it == MAX_EXPANSIONS - 1)
        Pd = P[np.flatnonzero(done)].tocoo()
        rows.append(todo[done][Pd.row])
        cols.append(Pd.col)
        todo, P = todo[~done], P[np.flatnonzero(~done)]
    if len(todo):                                   # no expansion was needed at all
        Pd = P.tocoo()
        rows.append(todo[Pd.row])
        cols.append(Pd.col)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    S = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
    S.sort_indices()
    return S


def reconstruction_operator(nodes, elem, order):
    """Sparse coefficient operators (G_1, ..., G_d) with coef[:, m] = G_m @ elem_values.

    Depends only on the mesh: build once, apply to any number of fields. Raises the
    same errors as the per-element fit (too few neighbours, rank-deficient or
    ill-conditioned fit), for the first offending element. 'constant' gives ().
    """
    _check(order)
    if order == 'constant':
        return ()
    dim = DIMS[order]
    pts = np.asarray(nodes, float).T
    tri = np.asarray(elem).T
    ts = pts[tri]
    cc, cv = parent_geometry(ts)
    m = len(tri)
    area = 0.5 * np.abs((ts[:, 1, 0] - ts[:, 0, 0]) * (ts[:, 2, 1] - ts[:, 0, 1])
                        - (ts[:, 2, 0] - ts[:, 0, 0]) * (ts[:, 1, 1] - ts[:, 0, 1]))
    h = np.sqrt(area)
    scale = np.stack([h, h, h * h, h * h, h * h])[:dim]           # (dim, M)
    S = stencils(elem, len(pts), order)
    n = np.diff(S.indptr)
    data = np.zeros((dim, S.nnz))
    diag = np.zeros((dim, m))
    failures = {int(i): f'{order} reconstruction: element {i} has only {n[i]} neighbours'
                for i in np.flatnonzero(n < dim)}
    for size in np.unique(n[n >= dim]):
        el = np.flatnonzero(n == size)
        pos = S.indptr[el][:, None] + np.arange(size)                # (Mb, size) into S.indices
        ids = S.indices[pos]
        dx = cc[ids, 0] - cc[el, None, 0]
        dy = cc[ids, 1] - cc[el, None, 1]
        hh = h[el, None]
        cols = [dx / hh, dy / hh,
                (dx * dx + cv[ids, 0, 0] - cv[el, None, 0, 0]) / hh ** 2,
                (dx * dy + cv[ids, 0, 1] - cv[el, None, 0, 1]) / hh ** 2,
                (dy * dy + cv[ids, 1, 1] - cv[el, None, 1, 1]) / hh ** 2]
        X = np.stack(cols[:dim], axis=-1)                           # (Mb, size, dim)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        with np.errstate(divide='ignore', invalid='ignore'):
            rank = (s > np.finfo(float).eps * max(size, dim) * s[:, :1]).sum(axis=1)
            bad = (rank < dim) | ~(s[:, -1] / s[:, 0] >= RCOND_MIN)
            inv_s = np.where(bad[:, None], 0.0, 1.0 / s)
        for i in el[bad]:
            failures.setdefault(int(i), f'Rank-deficient {order} reconstruction for element {i}; '
                                        'use a larger or better-shaped mesh, or a lower order')
        pinv = np.einsum('bji,bj,bkj->bik', Vt, inv_s, U)            # (Mb, dim, size)
        coef = pinv / scale[:, el].T[:, :, None]
        data[:, pos] = coef.transpose(1, 0, 2)
        diag[:, el] = -coef.sum(axis=2).T                            # the fit is to v_ids - v_i
    if failures:
        raise ValueError(failures[min(failures)])
    return tuple((sp.csr_matrix((data[c], S.indices, S.indptr), shape=(m, m))
                  + sp.diags(diag[c])).tocsr() for c in range(dim))


def reconstruct(nodes, elem, elem_values, order='constant', operator=None):
    """Fit a mean-preserving reconstruction of ``order`` to element averages.

    Parameters
    ----------
    nodes : (2, N) array
    elem : (3, M) array
    elem_values : (M,) array of element averages
    order : 'constant', 'linear' or 'quadratic'
    operator : optional result of ``reconstruction_operator`` for this mesh and order,
        to avoid rebuilding it for every field
    """
    _check(order)
    pts = np.asarray(nodes, float).T
    tri = np.asarray(elem).T
    values = np.asarray(elem_values, float)
    cc, cv = parent_geometry(pts[tri])
    coef = np.zeros((len(tri), 5))
    if order == 'constant':
        return Reconstruction(order, values, cc, cv, coef)
    G = reconstruction_operator(nodes, elem, order) if operator is None else operator
    for c, g in enumerate(G):
        coef[:, c] = g @ values
    return Reconstruction(order, values, cc, cv, coef)


def evaluate(rec, parent, points):
    """Reconstruction of element(s) ``parent`` at ``points`` (n, 2)."""
    parent = np.asarray(parent, int)
    p = np.asarray(points, float)
    cc, cv, c = rec.centroids[parent], rec.moments[parent], rec.coef[parent]
    x, y = p[..., 0] - cc[..., 0], p[..., 1] - cc[..., 1]
    return (rec.values[parent] + c[..., 0] * x + c[..., 1] * y
            + c[..., 2] * (x * x - cv[..., 0, 0]) + c[..., 3] * (x * y - cv[..., 0, 1])
            + c[..., 4] * (y * y - cv[..., 1, 1]))


def sample_values(weights, elem_values, order, nodes=None, elem=None, parent_column=0,
                  has_points=False):
    """Value carried by each weight entry.

    ``weights`` is the array form of a package weight list. For ``order`` other
    than 'constant', its last two columns must be the child-centroid coordinates
    (``has_points``; weights computed with ``reconstruction`` set), and
    ``nodes``/``elem`` (source mesh, package convention) are needed.
    """
    _check(order)
    parent = weights[:, parent_column].astype(int)
    if order == 'constant':
        return np.asarray(elem_values, float)[parent]
    if not has_points:
        raise ValueError(f"reconstruction='{order}' needs weights with sample positions: "
                         f"compute the weights with reconstruction='{order}'")
    if nodes is None or elem is None:
        raise ValueError(f"reconstruction='{order}' needs the source nodes and elements")
    rec = reconstruct(nodes, elem, elem_values, order)
    q = evaluate(rec, parent, weights[:, -2:])
    # Discrete mean correction: the one-centroid-per-child rule integrates linear
    # functions exactly but not quadratics. Shift each parent's samples so that
    # their mean equals the element average again; with all children retained
    # this restores exact conservation (for 'linear' the shift is roundoff).
    n = len(rec.values)
    count = np.bincount(parent, minlength=n)
    mean = np.bincount(parent, weights=q, minlength=n) / np.maximum(count, 1)
    return q + (rec.values - mean)[parent]
