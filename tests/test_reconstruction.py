import numpy as np
import pytest
from scipy.spatial import Delaunay

from mesh_interpolation_tools import tri2arb, tri2reg, conservative_interp_tri2tri
from mesh_interpolation_tools.reconstruction import evaluate, reconstruct
import importlib

T2R = importlib.import_module('mesh_interpolation_tools.tri2reg')
T2T = importlib.import_module('mesh_interpolation_tools.tri2tri')


def lattice(n, jitter=.15, seed=0):
    """Jittered lattice of the unit square, package convention (2, N), (3, M)."""
    xx, yy = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    p = np.column_stack([xx.ravel(), yy.ravel()])
    inner = ((p > 0) & (p < 1)).all(axis=1)
    p[inner] += np.random.default_rng(seed).uniform(-jitter / n, jitter / n, (inner.sum(), 2))
    return p.T, Delaunay(p).simplices.T


def areas(nodes, elem):
    t = nodes.T[elem.T]
    return 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                        - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))


def cell_means(nodes, elem, f, n=8):
    """Accurate element averages (Duffy-Gauss)."""
    z, w = np.polynomial.legendre.leggauss(n)
    z, w = (z + 1) / 2, w / 2
    u, v = np.meshgrid(z, z, indexing='ij')
    wu, wv = np.meshgrid(w, w, indexing='ij')
    out = []
    for t in nodes.T[elem.T]:
        p = t[0] + u[..., None] * (t[1] - t[0]) + (1 - u[..., None]) * v[..., None] * (t[2] - t[0])
        out.append(np.sum(2 * wu * wv * (1 - u) * f(p[..., 0], p[..., 1])))
    return np.array(out)


@pytest.mark.parametrize('order,f', [
    ('linear', lambda x, y: 1 + 2 * x - 3 * y),
    ('quadratic', lambda x, y: 1 + .3 * x + .2 * y + .4 * x * x - .2 * x * y + .1 * y * y)])
def test_reconstruction_exact_for_its_polynomial_degree(order, f):
    nodes, elem = lattice(6)
    vals = cell_means(nodes, elem, f)
    rec = reconstruct(nodes, elem, vals, order)
    pts = nodes.T[elem.T].mean(axis=1) + .01
    np.testing.assert_allclose(evaluate(rec, np.arange(elem.shape[1]), pts), f(pts[:, 0], pts[:, 1]),
                               atol=1e-11)


def test_constant_default_unchanged_and_weights_format():
    nodes, elem = lattice(5)
    field = np.sin(3 * nodes[0]) + nodes[1]
    ax = np.linspace(0, 1, 8)
    w, *_ = T2R.calculate_interpolation_weights(nodes, elem, ax, ax, n_processes=1)
    assert len(w[0]) == 4
    w2, *_ = T2R.calculate_interpolation_weights(nodes, elem, ax, ax, n_processes=1, reconstruction='linear')
    assert len(w2[0]) == 6 and len(w2) == len(w)
    _, _, h_old = tri2reg(nodes, elem, field, ax, ax, n_processes=1)
    _, _, h_new = tri2reg(nodes, elem, field, ax, ax, n_processes=1, reconstruction='constant',
                          normalization='sampled')
    np.testing.assert_array_equal(h_old, h_new)


@pytest.mark.parametrize('func', [tri2reg, tri2arb])
@pytest.mark.parametrize('order', ['constant', 'linear', 'quadratic'])
def test_rectangular_conservation(func, order):
    nodes, elem = lattice(6)
    vals = cell_means(nodes, elem, lambda x, y: 1 + .5 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y))
    total = vals @ areas(nodes, elem)
    gx = np.r_[0, np.cumsum(np.linspace(1, 2, 9))] / np.linspace(1, 2, 9).sum()
    gy = np.linspace(0, 1, 9)
    A = np.outer(np.diff(gy), np.diff(gx))
    _, _, qa = func(nodes, elem, None, gx, gy, n_processes=1, reconstruction=order,
                    normalization='physical', elem_values=vals)
    assert abs((qa * A).sum() - total) < 1e-12
    _, _, qw = func(nodes, elem, None, gx, gy, n_processes=1, reconstruction=order, elem_values=vals)
    W = qa * A / np.where(qw != 0, qw, 1)   # sampled area recovered from both outputs
    assert abs((qw * W).sum() - total) < 1e-10


def test_tri2tri_samples_source_and_conserves():
    src_nodes, src_elem = lattice(6, seed=1)
    tgt_nodes, tgt_elem = lattice(5, jitter=.2, seed=2)
    vals = np.linspace(1, 2, src_elem.shape[1])
    total = vals @ areas(src_nodes, src_elem)
    A_t = areas(tgt_nodes, tgt_elem)
    for order in ('constant', 'linear', 'quadratic'):
        q = conservative_interp_tri2tri(src_nodes, src_elem, None, tgt_nodes, tgt_elem, 3, 1,
                                        reconstruction=order, normalization='physical', elem_values=vals)
        assert abs(q @ A_t - total) < 1e-12
    w, _ = T2T.calculate_tri2tri_weights(src_nodes, src_elem, tgt_nodes, tgt_elem, 2, 1)
    assert len(w) == src_elem.shape[1] * 16        # every source child is assigned once
    one = conservative_interp_tri2tri(src_nodes, src_elem, None, tgt_nodes, tgt_elem, 2, 1,
                                      elem_values=np.ones(src_elem.shape[1]))
    np.testing.assert_allclose(one, 1, rtol=1e-12)  # sampled normalization reproduces constants


def test_nonconstant_requires_points():
    nodes, elem = lattice(4)
    ax = np.linspace(0, 1, 5)
    w, gx, gy, am = T2R.calculate_interpolation_weights(nodes, elem, ax, ax, n_processes=1)
    with pytest.raises(ValueError):
        T2R.apply_interpolation_weights(w, am, elem.T, nodes[0], 1, reconstruction='linear', nodes=nodes)


# ---------------------------------------------------------------- WP24: fit-once operator
def _reconstruct_loop(nodes, elem, elem_values, order):
    """Frozen copy of the per-element least-squares loop (before WP24), the reference."""
    from mesh_interpolation_tools.reconstruction import parent_geometry
    pts = np.asarray(nodes, float).T
    tri = np.asarray(elem).T
    values = np.asarray(elem_values, float)
    ts = pts[tri]
    cc, cv = parent_geometry(ts)
    n = len(tri)
    coef = np.zeros((n, 5))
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
            raise ValueError(f'Rank-deficient {order} reconstruction for element {i}')
        coef[i, :dim] = fit / np.array([h, h, h * h, h * h, h * h])[:dim]
    return coef


@pytest.mark.parametrize('order', ['linear', 'quadratic'])
@pytest.mark.parametrize('n,jitter', [(3, .15), (6, .15), (9, .3)])
def test_operator_matches_loop_reference(order, n, jitter):
    nodes, elem = lattice(n, jitter=jitter, seed=n)
    v = np.random.default_rng(1).normal(size=elem.shape[1])
    ref = _reconstruct_loop(nodes, elem, v, order)
    got = reconstruct(nodes, elem, v, order).coef
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())


def test_operator_raises_like_loop():
    nodes = np.array([[0., 1., 0.], [0., 0., 1.]])        # a single triangle
    elem = np.array([[0], [1], [2]])
    with pytest.raises(ValueError, match='has only 0 neighbours'):
        reconstruct(nodes, elem, np.ones(1), 'linear')
    nodes, elem = lattice(1, jitter=0)                      # two triangles: 1 neighbour each
    with pytest.raises(ValueError, match='element 0 has only 1 neighbours'):
        reconstruct(nodes, elem, np.ones(2), 'linear')


@pytest.mark.parametrize('order', ['linear', 'quadratic'])
@pytest.mark.parametrize('normalization', ['sampled', 'physical'])
def test_weights_operator_matches_loop_deposits(order, normalization):
    """Weights.apply with the one-matrix operator equals the pre-WP24 deposit formula,
    including partial coverage and several fields at once."""
    from mesh_interpolation_tools.weights import grid_weights, triangle_weights
    nodes, elem = lattice(7, seed=3)
    rng = np.random.default_rng(2)
    V = rng.normal(size=(elem.shape[1], 3))
    gx, gy = np.linspace(-.05, .8, 10), np.linspace(.1, 1.1, 8)   # partial coverage
    nt, et = lattice(4, seed=5)
    for w in (grid_weights(nodes, elem, gx, gy, k=3, reconstruction=order),
              triangle_weights(nodes, elem, nt * .9 + .05, et, k=3, reconstruction=order)):
        colsum_b = np.asarray(w.matrix.sum(axis=0)).ravel()
        colsum_m = np.column_stack([np.asarray(m.sum(axis=0)).ravel() for m in w.moments])
        ref = []
        for f in range(V.shape[1]):
            c = _reconstruct_loop(nodes, elem, V[:, f], order)[:, :len(w.moments)]
            shift = -np.divide((c * colsum_m).sum(1), colsum_b, out=np.zeros_like(colsum_b),
                               where=colsum_b > 0)
            S = w.matrix @ (V[:, f] + shift)
            for m, cm in zip(w.moments, c.T):
                S = S + m @ cm
            ref.append(S)
        ref = np.column_stack(ref)
        got = w.deposits(V)
        assert np.allclose(got, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
        q = w.apply(V, normalization=normalization)
        assert q.shape == w.target_shape + (3,)
