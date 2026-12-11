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

RECONSTRUCTIONS = ('constant', 'linear', 'quadratic')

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


def reconstruct(nodes, elem, elem_values, order='constant'):
    """Fit a mean-preserving reconstruction of ``order`` to element averages.

    Parameters
    ----------
    nodes : (2, N) array
    elem : (3, M) array
    elem_values : (M,) array of element averages
    order : 'constant', 'linear' or 'quadratic'
    """
    _check(order)
    pts = np.asarray(nodes, float).T
    tri = np.asarray(elem).T
    values = np.asarray(elem_values, float)
    ts = pts[tri]                                  # (M, 3, 2)
    cc, cv = parent_geometry(ts)
    n = len(tri)
    coef = np.zeros((n, 5))
    if order == 'constant':
        return Reconstruction(order, values, cc, cv, coef)
    area = 0.5 * np.abs((ts[:, 1, 0] - ts[:, 0, 0]) * (ts[:, 2, 1] - ts[:, 0, 1])
                        - (ts[:, 2, 0] - ts[:, 0, 0]) * (ts[:, 1, 1] - ts[:, 0, 1]))
    vertex = [set() for _ in range(len(pts))]
    for i, t in enumerate(tri):
        for v in t:
            vertex[v].add(i)
    neigh = [set().union(*(vertex[v] for v in t)) - {i} for i, t in enumerate(tri)]
    dim = 2 if order == 'linear' else 5
    for i in range(n):
        pool = set(neigh[i])
        frontier = set(pool)
        for _ in range(3):
            if len(pool) >= max(2 * dim, dim + 3):
                break
            frontier = set().union(*(neigh[j] for j in frontier)) - pool - {i} if frontier else set()
            pool |= frontier
        ids = np.array(sorted(pool), dtype=int)
        if len(ids) < dim:
            raise ValueError(f'{order} reconstruction: element {i} has only {len(ids)} neighbours')
        dd = cc[ids] - cc[i]
        h = np.sqrt(area[i])
        dx, dy = dd[:, 0], dd[:, 1]
        X = np.column_stack([dx / h, dy / h,
                             (dx * dx + cv[ids, 0, 0] - cv[i, 0, 0]) / h ** 2,
                             (dx * dy + cv[ids, 0, 1] - cv[i, 0, 1]) / h ** 2,
                             (dy * dy + cv[ids, 1, 1] - cv[i, 1, 1]) / h ** 2])[:, :dim]
        fit, _, rank, s = np.linalg.lstsq(X, values[ids] - values[i], rcond=None)
        if rank < dim or s[-1] / s[0] < 1e-12:
            raise ValueError(f'Rank-deficient {order} reconstruction for element {i}; '
                             'use a larger or better-shaped mesh, or a lower order')
        coef[i, :dim] = fit / np.array([h, h, h * h, h * h, h * h])[:dim]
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
