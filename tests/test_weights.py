"""The sparse core (weights.py) must reproduce the list-based weight functions."""
import importlib
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial import Delaunay

from mesh_interpolation_tools import conservative_interp_tri2tri, grid_weights, tri2arb, tri2reg, triangle_weights
from mesh_interpolation_tools.weights import (_accumulate, _by_blocks, _entries, child_barycentric,
                                              subdivision_levels, triangle_areas)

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


# ---------------------------------------------------------------- speed and memory of the core
def test_alternating_depths_match_legacy():
    """Triangles of different depth alternate, so the entries of a chunk are not contiguous."""
    nodes, elem = lattice(8)
    nodes[0] = nodes[0] ** 3
    elem = elem[:, np.random.default_rng(0).permutation(elem.shape[1])]
    g = np.linspace(0, 1, 10)
    w = grid_weights(nodes, elem, g, g, chunk_samples=300)
    assert len(np.unique(w.k)) > 2 and (np.diff(w.k) != 0).mean() > 0.3
    np.testing.assert_allclose(w.matrix.toarray(),
                               legacy_grid_matrix(T2R, 'calculate_interpolation_weights', nodes, elem, g, g),
                               rtol=1e-12, atol=0)


@pytest.mark.parametrize('k', [0, 1, 3])
def test_entries_match_a_plain_loop(k):
    rng = np.random.default_rng(k)
    n, m = 40, 4 ** k
    cell = rng.integers(-1, 5, (n, m))
    cell[3] = -1                                            # a triangle completely outside
    values = [rng.random(n * m), rng.normal(size=n * m)]
    count, retained, cells, sums = _entries(cell, k, values)
    pos = 0
    for i in range(n):
        found = sorted(set(cell[i]) - {-1})
        assert count[i] == len(found) and retained[i] == (cell[i] >= 0).sum()
        assert cells[pos:pos + len(found)].tolist() == found
        for j, c in enumerate(found):
            for v, total in zip(values, sums):
                np.testing.assert_allclose(total[pos + j], v.reshape(n, m)[i][cell[i] == c].sum(), rtol=1e-13)
        pos += len(found)
    assert pos == len(cells)


def test_cells_outside_the_target_raise():
    nodes, elem = lattice(3)
    areas, k = triangle_areas(nodes.T[elem.T]), np.ones(elem.shape[1], int)
    for cell, valid in ((3, True), (4, False)):             # a target of 4 cells
        args = (nodes, elem, areas, k, lambda pts: np.full(len(pts), cell), 4, 'constant', 1000)
        if valid:
            np.testing.assert_allclose(_accumulate(*args)[0].sum(), areas.sum())
        else:
            with pytest.raises(ValueError, match='outside the target'):
                _accumulate(*args)


def test_blocks_do_not_change_the_geometry():
    nodes, elem = lattice(9)
    for fn in (triangle_areas, lambda V: subdivision_levels(V, 0.02)):
        np.testing.assert_array_equal(_by_blocks(fn, nodes, elem, size=7), fn(nodes.T[elem.T]))


def test_apply_reuses_the_sampled_area():
    nodes, elem = lattice(6)
    v, g = values_for(elem), np.linspace(-0.2, 1, 7)        # first row and column: no samples
    fields = np.column_stack([v, 2 * v])
    w = grid_weights(nodes, elem, g, g, k=2)
    q, q2 = w.apply(v), w.apply(fields)
    assert np.isnan(q[0]).all() and np.isfinite(q[1:, 1:]).all()
    np.testing.assert_array_equal(w.apply(v, empty=-9.)[0], np.full(6, -9.))
    np.testing.assert_array_equal(w.apply(fields, empty=0.)[0], np.zeros((6, 2)))
    area = w.sampled_area
    np.testing.assert_array_equal(area, np.asarray(w.matrix.sum(axis=1)).ravel())
    area[:] = -1                                            # a copy: the weights do not change
    np.testing.assert_array_equal(w.apply(v), q)
    np.testing.assert_array_equal(w.apply(fields), q2)
    w.matrix = None                                         # neither B nor its row sums are needed again
    np.testing.assert_array_equal(w.apply(v), q)


def test_memory_of_the_build():
    """Peak memory per non-zero: 100 bytes with (row, column, value) triplets, about half without."""
    nodes, elem = lattice(150)
    g = np.linspace(0, 1, 136)
    tracemalloc.start()
    try:
        w = grid_weights(nodes, elem, g, g, k=1, chunk_samples=2000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f'{peak / w.matrix.nnz:.0f} bytes per non-zero')
    assert peak / w.matrix.nnz < 70
