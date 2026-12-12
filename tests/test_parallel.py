"""Parallel execution (WP20): results must be bit-identical for every number of workers."""
import os
import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.spatial import Delaunay

from mesh_interpolation_tools import conservative_interp_tri2tri, grid_weights, tri2reg, triangle_weights
from mesh_interpolation_tools.weights import TriangulationLocator, _patches, resolve_workers


def lattice(n, jitter=.15, seed=0):
    xx, yy = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    p = np.column_stack([xx.ravel(), yy.ravel()])
    inner = ((p > 0) & (p < 1)).all(axis=1)
    p[inner] += np.random.default_rng(seed).uniform(-jitter / n, jitter / n, (inner.sum(), 2))
    return p.T, Delaunay(p).simplices.T


def assert_same_weights(a, b):
    for x, y in zip((a.matrix,) + a.moments, (b.matrix,) + b.moments):
        x, y = x.tocsr(), y.tocsr()
        x.sort_indices()
        y.sort_indices()
        assert_array_equal(x.indptr, y.indptr)
        assert_array_equal(x.indices, y.indices)
        assert_array_equal(x.data, y.data)                 # exact, not approximate
    assert_array_equal(a.retained_samples, b.retained_samples)
    assert_array_equal(a.k, b.k)


NODES, ELEM = lattice(9)
GX = np.linspace(0, 1, 14)
PARTIAL = np.linspace(0.2, 0.7, 8)                          # part of the source outside


@pytest.mark.parametrize('order', ['constant', 'quadratic'])
@pytest.mark.parametrize('k', [None, 3])                    # automatic (mixed) and fixed depth
@pytest.mark.parametrize('gx', [GX, PARTIAL], ids=['full', 'partial'])
def test_grid_weights_identical_for_any_thread_count(order, k, gx):
    serial = grid_weights(NODES, ELEM, gx, gx, k=k, reconstruction=order)
    for workers in (2, 3, 8):
        assert_same_weights(serial, grid_weights(NODES, ELEM, gx, gx, k=k, reconstruction=order,
                                                 workers=workers, chunk_samples=500))


def test_automatic_depths_are_mixed():
    nodes = NODES.copy()
    nodes[:, 0] = [-0.5, -0.5]                              # one large triangle -> deeper k
    w = grid_weights(nodes, ELEM, GX, GX)
    assert len(np.unique(w.k)) > 1
    for workers in (2, 4):
        assert_same_weights(w, grid_weights(nodes, ELEM, GX, GX, workers=workers))


@pytest.mark.parametrize('order', ['constant', 'quadratic'])
def test_triangle_weights_identical_for_any_thread_count(order):
    nodes_t, elem_t = lattice(5, seed=3)
    serial = triangle_weights(NODES, ELEM, nodes_t, elem_t, k=3, reconstruction=order)
    for workers in (2, 3):
        assert_same_weights(serial, triangle_weights(NODES, ELEM, nodes_t, elem_t, k=3,
                                                     reconstruction=order, workers=workers))


def test_process_executor_identical():
    nodes_t, elem_t = lattice(5, seed=3)
    assert_same_weights(grid_weights(NODES, ELEM, GX, GX, k=3, reconstruction='quadratic'),
                        grid_weights(NODES, ELEM, GX, GX, k=3, reconstruction='quadratic',
                                     workers=2, executor='process'))
    assert_same_weights(triangle_weights(NODES, ELEM, nodes_t, elem_t, k=2),
                        triangle_weights(NODES, ELEM, nodes_t, elem_t, k=2, workers=2,
                                         executor='process'))


def test_wrappers_identical_with_n_processes():
    f = np.sin(3 * NODES[0]) + NODES[1]
    ref = tri2reg(NODES, ELEM, f, GX, GX, reconstruction='linear')[2]
    assert_array_equal(ref, tri2reg(NODES, ELEM, f, GX, GX, n_processes=3, reconstruction='linear')[2])
    nodes_t, elem_t = lattice(4, seed=5)
    ref = conservative_interp_tri2tri(NODES, ELEM, f, nodes_t, elem_t, k_subdivide=2)
    assert_array_equal(ref, conservative_interp_tri2tri(NODES, ELEM, f, nodes_t, elem_t, k_subdivide=2,
                                                        n_processes=2))


def test_resolve_workers_and_errors():
    assert resolve_workers(None) == 1
    assert resolve_workers(1) == 1
    assert resolve_workers(4) == 4
    assert resolve_workers(-1) == (os.cpu_count() or 1)
    for bad in (0, -2):
        with pytest.raises(ValueError):
            resolve_workers(bad)
    with pytest.raises(ValueError):
        grid_weights(NODES, ELEM, GX, GX, k=1, workers=2, executor='mpi')


def test_patches_balance_samples():
    k = np.array([0] * 30 + [3] * 2 + [0] * 30)
    p = _patches(k, 4)
    assert p[0][0] == 0 and p[-1][1] == len(k)
    assert all(a < b for a, b in p) and all(p[i][1] == p[i + 1][0] for i in range(len(p) - 1))
    assert _patches(k, 1) == [(0, len(k))]
    assert _patches(np.array([], int), 3) == [(0, 0)]
    assert len(_patches(np.zeros(2, int), 8)) == 2          # never more patches than triangles


def test_triangulation_locator_pickles():
    nodes_t, elem_t = lattice(3)
    loc = pickle.loads(pickle.dumps(TriangulationLocator(nodes_t, elem_t)))
    pts = np.array([[0.5, 0.5], [2.0, 2.0]])
    assert loc(pts)[0] >= 0 and loc(pts)[1] == -1
