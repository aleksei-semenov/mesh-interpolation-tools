"""The sparse core (weights.py) must reproduce the list-based weight functions."""
import importlib

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial import Delaunay

from mesh_interpolation_tools import conservative_interp_tri2tri, grid_weights, tri2arb, tri2reg, triangle_weights
from mesh_interpolation_tools.weights import child_barycentric, subdivision_levels

T2R = importlib.import_module('mesh_interpolation_tools.tri2reg')
T2A = importlib.import_module('mesh_interpolation_tools.tri2arb')
T2T = importlib.import_module('mesh_interpolation_tools.tri2tri')
ORDERS = ('constant', 'linear', 'quadratic')


def lattice(n, jitter=.15, seed=0):
    xx, yy = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    p = np.column_stack([xx.ravel(), yy.ravel()])
    inner = ((p > 0) & (p < 1)).all(axis=1)
    p[inner] += np.random.default_rng(seed).uniform(-jitter / n, jitter / n, (inner.sum(), 2))
    return p.T, Delaunay(p).simplices.T


def values_for(elem, seed=1):
    return np.random.default_rng(seed).uniform(0.5, 1.5, elem.shape[1])


def legacy_grid_matrix(module, calc, nodes, elem, gx, gy, k=None, monkeypatch=None):
    if k is not None:
        monkeypatch.setattr(module, 'compute_required_subdivisions', lambda *a, **kw: k)
    w, gx, gy, _ = getattr(module, calc)(nodes, elem, gx, gy, n_processes=1)
    e, j, i, a = (np.asarray(c) for c in zip(*w))
    nx = len(gx) - 1
    return sp.coo_matrix((a, (j.astype(int) * nx + i.astype(int), e.astype(int))),
                         shape=(nx * (len(gy) - 1), elem.shape[1])).toarray()


def test_child_template():
    for k in range(5):
        lam = child_barycentric(k)
        assert lam.shape == (4 ** k, 3) and (lam > 0).all()
        np.testing.assert_allclose(lam.mean(0), 1 / 3)


def test_subdivision_levels_match_package():
    nodes, elem = lattice(7)
    V = nodes.T[elem.T]
    right = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 0], [2, 0], [0, 2]]], float)  # exact powers of 2
    V = np.concatenate([V, right])
    for h in (1.0, 0.5, 0.2, 1 / 7, 0.05, 0.01, 1e-4):
        ref = [T2R.compute_required_subdivisions(t, h) for t in V]
        np.testing.assert_array_equal(subdivision_levels(V, h), ref)


@pytest.mark.parametrize('module,calc', [(T2R, 'calculate_interpolation_weights'),
                                         (T2A, 'calculate_interpolation_weights_arb')])
@pytest.mark.parametrize('n_target', [3, 9, 16])
def test_grid_matrix_matches_legacy_adaptive_k(module, calc, n_target):
    nodes, elem = lattice(8)
    gx = np.linspace(0, 1, n_target + 1)
    gy = np.r_[0, np.cumsum(np.linspace(1, 2, n_target))] / np.linspace(1, 2, n_target).sum()
    w = grid_weights(nodes, elem, gx, gy, chunk_samples=300)          # many chunks
    np.testing.assert_allclose(w.matrix.toarray(), legacy_grid_matrix(module, calc, nodes, elem, gx, gy),
                               rtol=1e-12, atol=0)


@pytest.mark.parametrize('k', [0, 2, 4])
def test_grid_matrix_matches_legacy_fixed_k(k, monkeypatch):
    nodes, elem = lattice(5)
    g = np.linspace(0, 1, 8)
    w = grid_weights(nodes, elem, g, g, k=k)
    ref = legacy_grid_matrix(T2R, 'calculate_interpolation_weights', nodes, elem, g, g, k=k, monkeypatch=monkeypatch)
    np.testing.assert_allclose(w.matrix.toarray(), ref, rtol=1e-12, atol=0)
    assert w.n_samples == elem.shape[1] * 4 ** k


def test_partial_coverage_matches_legacy():
    nodes, elem = lattice(6)
    g = np.linspace(0.2, 0.7, 6)                                        # grid covers part of the mesh
    w = grid_weights(nodes, elem, g, g)
    np.testing.assert_allclose(w.matrix.toarray(),
                               legacy_grid_matrix(T2R, 'calculate_interpolation_weights', nodes, elem, g, g),
                               rtol=1e-12, atol=0)
    assert (w.retained_samples < 4 ** w.k).any() and (w.retained_samples == 0).any()


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('normalization', ['sampled', 'physical'])
@pytest.mark.parametrize('func,module,calc,apply', [
    (tri2reg, T2R, 'calculate_interpolation_weights', 'apply_interpolation_weights'),
    (tri2arb, T2A, 'calculate_interpolation_weights_arb', 'apply_interpolation_weights_arb')])
def test_grid_functions_match_legacy(func, module, calc, apply, order, normalization):
    nodes, elem = lattice(7, seed=4)
    v = values_for(elem)
    gx = np.r_[0, np.cumsum(np.linspace(1, 3, 9))] / np.linspace(1, 3, 9).sum()
    gy = np.linspace(0, 1, 8)
    _, _, new = func(nodes, elem, None, gx, gy, reconstruction=order, normalization=normalization, elem_values=v)
    w, gx2, gy2, am = getattr(module, calc)(nodes, elem, gx, gy, n_processes=1, reconstruction=order)
    old = getattr(module, apply)(w, am, elem.T, None, 1, reconstruction=order, nodes=nodes, elem_values=v,
                                 normalization=normalization, grid_x=gx2, grid_y=gy2)
    np.testing.assert_allclose(new, old, rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('normalization', ['sampled', 'physical'])
def test_tri2tri_matches_legacy(order, normalization):
    src_nodes, src_elem = lattice(6, seed=1)
    tgt_nodes, tgt_elem = lattice(5, jitter=.2, seed=2)
    v = values_for(src_elem)
    new = conservative_interp_tri2tri(src_nodes, src_elem, None, tgt_nodes, tgt_elem, 2,
                                      reconstruction=order, normalization=normalization, elem_values=v)
    w, areas = T2T.calculate_tri2tri_weights(src_nodes, src_elem, tgt_nodes, tgt_elem, 2, 1, reconstruction=order)
    old = T2T.apply_tri2tri_weights(w, v, areas, 1, reconstruction=order, nodes_src=src_nodes,
                                    elem_src=src_elem, normalization=normalization)
    np.testing.assert_allclose(new, old, rtol=1e-11, atol=1e-14)


def test_several_fields_at_once():
    nodes, elem = lattice(6)
    g = np.linspace(0, 1, 7)
    V = np.column_stack([values_for(elem, s) for s in range(3)])
    for order in ORDERS:
        w = grid_weights(nodes, elem, g, g, k=2, reconstruction=order)
        both = w.apply(V)
        assert both.shape == (6, 6, 3)
        for f in range(3):
            np.testing.assert_allclose(both[..., f], w.apply(V[:, f]), rtol=1e-13)


def test_conservation_and_memory():
    nodes, elem = lattice(10)
    g = np.linspace(0, 1, 13)
    v = values_for(elem)
    for order in ORDERS:
        w = grid_weights(nodes, elem, g, g, k=4, reconstruction=order)
        q = w.apply(v, normalization='physical').ravel()
        np.testing.assert_allclose(q @ w.target_areas, v @ w.source_areas, rtol=1e-12)
    w = grid_weights(nodes, elem, g, g, k=4)
    assert w.matrix.nnz < w.n_samples / 50          # one entry per (cell, triangle), not per child
    tw = triangle_weights(nodes, elem, *lattice(4, seed=5), k=3)
    np.testing.assert_allclose(tw.sampled_area.sum(), tw.source_areas.sum(), rtol=1e-12)
