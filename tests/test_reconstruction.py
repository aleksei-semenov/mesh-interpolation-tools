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
