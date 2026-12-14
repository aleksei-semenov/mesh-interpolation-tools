"""Spherical meshes: geometry, HEALPix and longitude-latitude targets (sphere.py, tri2healpix.py)."""
import importlib
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mesh_interpolation_tools import (conservative_interp_spherical_tri2healpix, grid_weights,
                                      healpix_weights, lonlat_to_xyz, lonlat_weights)
from mesh_interpolation_tools.reconstruction import element_values_from_nodes
from mesh_interpolation_tools.sphere import (HealpixLocator, LonLatLocator, healpix_pixels,
                                             spherical_children, spherical_triangle_areas)
from mesh_interpolation_tools.weights import child_barycentric

T2H = importlib.import_module('mesh_interpolation_tools.tri2healpix')
SPHERE = 4 * np.pi
LON, LAT = np.linspace(-180, 180, 37), np.linspace(-90, 90, 19)         # 10 degree grid
TARGETS = {'ring': lambda n, e, **kw: healpix_weights(n, e, 8, **kw),
           'nested': lambda n, e, **kw: healpix_weights(n, e, 8, nest=True, **kw),
           'lonlat': lambda n, e, **kw: lonlat_weights(n, e, LON, LAT, **kw)}


def closed_mesh(n=400, seed=0):
    """Closed mesh in a random orientation, so that nothing is aligned with a target grid."""
    nodes, elem = T2H.generate_spherical_triangular_mesh(n)
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q @ nodes, elem


def unit_vectors(n, seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1)[:, None]


def mean_z(V):
    """Exact mean of z over spherical triangles V (M, 3, 3), from their vector areas."""
    total = np.zeros(len(V))
    for i in range(3):
        a, b = V[:, i], V[:, (i + 1) % 3]
        n = np.cross(a, b)
        s = np.linalg.norm(n, axis=1)
        total += np.arctan2(s, (a * b).sum(1)) * n[:, 2] / s / 2
    orientation = np.sign(np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2])))
    return total * orientation / spherical_triangle_areas(V)


# ---------------------------------------------------------------- geometry
def test_octant_area():
    """The first versions of tri2healpix returned 0 here (angles between chords, not arcs)."""
    assert_allclose(T2H.spherical_triangle_area(np.eye(3)), np.pi / 2, rtol=1e-15)
    assert_allclose(T2H.spherical_triangle_area(6371e3 * np.eye(3)[[0, 2, 1]]), np.pi / 2, rtol=1e-15)


def test_areas_match_lhuilier():
    V = unit_vectors(3000).reshape(-1, 3, 3)
    a, b, c = (np.arccos(np.clip((V[:, i] * V[:, j]).sum(1), -1, 1)) for i, j in ((1, 2), (2, 0), (0, 1)))
    s = (a + b + c) / 2
    t = np.tan(s / 2) * np.tan((s - a) / 2) * np.tan((s - b) / 2) * np.tan((s - c) / 2)
    assert_allclose(spherical_triangle_areas(V), 4 * np.arctan(np.sqrt(t)), rtol=1e-7)


@pytest.mark.parametrize('size', [1e-3, 1e-5, 1e-7])
def test_small_areas_keep_their_precision(size):
    """At size 1e-7 (0.6 m on Earth) the area is 5e-15: cancellation would destroy it."""
    nodes = lonlat_to_xyz(np.degrees([0, size, 0]), np.degrees([0, 0, size]))
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))   # on the equator it would stay hidden
    assert_allclose(spherical_triangle_areas((q @ nodes).T[None])[0], size ** 2 / 2, rtol=max(1e-8, size ** 2))


@pytest.mark.parametrize('n', [4, 50, 3000])
def test_mesh_generator_is_closed(n):
    nodes, elem = T2H.generate_spherical_triangular_mesh(n)
    assert nodes.shape == (3, n) and elem.shape == (3, 2 * n - 4)       # Euler: closed, no overlap
    assert_allclose(spherical_triangle_areas(nodes.T[elem.T]).sum(), SPHERE, rtol=1e-12)


def test_lonlat_to_xyz():
    assert_allclose(lonlat_to_xyz([0, 90, -180, 12], [0, 0, 0, 90]).T,
                    [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-15)
    lon, lat = np.array([10., -170.]), np.array([-60., 33.])
    assert_allclose(lonlat_to_xyz(lon, lat), lonlat_to_xyz(np.radians(lon), np.radians(lat), degrees=False))
    with pytest.raises(ValueError, match='latitudes'):
        lonlat_to_xyz([10, 20], [100, 120])                             # e.g. lon and lat swapped
    with pytest.raises(ValueError, match='latitudes'):
        lonlat_to_xyz(lon, lat, degrees=False)                          # degrees passed as radians


def test_children_carry_their_solid_angle():
    """On an octant the child areas differ by a factor of 5; equal shares would be wrong."""
    k, m = 4, 2 ** 4
    lam = child_barycentric(k)
    V = np.eye(3)[None]
    pts, share = spherical_children(V, spherical_triangle_areas(V), lam)
    up = np.round(3 * m * lam[:, 1]).astype(int) % 3 == 1
    offsets = np.array([[-1, -1], [2, -1], [-1, 2]]) / (3 * m)
    st = lam[:, None, 1:] + np.where(up[:, None, None], offsets, -offsets)
    corners = np.concatenate([1 - st.sum(-1, keepdims=True), st], axis=-1)          # (4^k, 3, 3), on the flat triangle
    exact = spherical_triangle_areas(corners / np.linalg.norm(corners, axis=-1, keepdims=True))
    assert_allclose(exact.sum(), np.pi / 2, rtol=1e-13)                             # the children tile the octant
    assert exact.max() / exact.min() > 4
    assert_allclose(share, exact, rtol=0.01)
    assert_allclose(np.linalg.norm(pts, axis=1), 1, rtol=1e-15)


# ---------------------------------------------------------------- HEALPix lookup
def healpix_points(nside, pix, x, y):
    """Unit vectors at positions (x, y) in (0, 1)^2 inside NESTED pixels.

    Inverse HEALPix projection, written independently of ``healpix_pixels``: base pixels are
    unit squares standing on a corner, in three rows of four; polar rows shrink as 1 - |z|.
    """
    face, inner = np.divmod(pix, nside ** 2)
    ix = sum(((inner >> 2 * b) & 1) << b for b in range(12))
    iy = sum(((inner >> 2 * b + 1) & 1) << b for b in range(12))
    x, y = (ix + x) / nside, (iy + y) / nside
    row, col = np.divmod(face, 4)                                       # 0 north, 1 equator, 2 south
    u = col + np.where(row == 1, 0, .5) + (x - y) / 2                   # longitude, quarter turns
    v = (1 - row) / 2 + (x + y - 1) / 2                                 # -1 (south pole) ... 1 (north pole)
    cap = np.abs(v) > .5
    size = np.where(cap, 2 * (1 - np.abs(v)), 1)                        # relative length of the parallel
    lon = np.where(cap, col + .5 + (u - col - .5) / size, u) * np.pi / 2
    z = np.where(cap, np.sign(v) * (1 - size ** 2 / 3), 4 * v / 3)
    s = np.where(cap, size * np.sqrt((2 - size ** 2 / 3) / 3), np.sqrt(1 - np.minimum(z ** 2, 1)))
    return np.column_stack([s * np.cos(lon), s * np.sin(lon), z])


@pytest.mark.parametrize('nside', [1, 2, 4, 16, 1024])
def test_healpix_nested_pixels(nside):
    rng = np.random.default_rng(nside)
    npix = 12 * nside ** 2
    pix = np.repeat(np.arange(npix), 20) if npix < 5000 else rng.integers(0, npix, 60_000)
    pts = healpix_points(nside, pix, *rng.uniform(1e-6, 1 - 1e-6, (2, len(pix))))
    assert_allclose(np.linalg.norm(pts, axis=1), 1, rtol=1e-14)
    assert_array_equal(healpix_pixels(nside, pts, nest=True), pix)


@pytest.mark.parametrize('nside', [1, 2, 4, 16, 64])
def test_healpix_ring_order(nside):
    """RING numbers the pixel centres from north to south and, on each parallel, eastwards."""
    npix = 12 * nside ** 2
    pts = healpix_points(nside, np.arange(npix), .5, .5)
    lon = np.round(np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2 * np.pi), 9) % np.round(2 * np.pi, 9)
    expected = np.empty(npix, int)
    expected[np.lexsort((lon, -np.round(pts[:, 2], 9)))] = np.arange(npix)
    assert_array_equal(healpix_pixels(nside, pts), expected)
    # RING and NESTED name the same pixel for every point, not only for the centres
    p = unit_vectors(50_000)
    assert_array_equal(healpix_pixels(nside, p), expected[healpix_pixels(nside, p, nest=True)])


def test_healpix_ring_any_nside():
    """RING also allows nside that is not a power of 2: equal pixel areas, all pixels reached."""
    counts = np.bincount(healpix_pixels(3, unit_vectors(400_000)), minlength=108)
    assert len(counts) == 108
    assert abs(counts / counts.mean() - 1).max() < 0.1


def test_healpix_special_points():
    """Poles, date line and the boundaries between belt and caps give valid pixels."""
    tiny = np.array([0, 1e-300, 1e-17, 1e-9, -1e-300, -1e-17, -1e-9])
    lon = np.concatenate([np.arange(-4, 5) * np.pi / 4, tiny])
    z = np.concatenate([[1, -1, 0, 2 / 3, -2 / 3], np.nextafter([2 / 3, -2 / 3], 0), np.nextafter([2 / 3, -2 / 3], 1)])
    lon, z = (g.ravel() for g in np.meshgrid(lon, z))
    s = np.sqrt(1 - z ** 2)
    pts = np.column_stack([s * np.cos(lon), s * np.sin(lon), z])
    for nside in (1, 2, 64, 2 ** 20):
        for nest in (False, True):
            p = healpix_pixels(nside, pts, nest)
            assert p.min() >= 0 and p.max() < 12 * nside ** 2
            assert (p[z == 1] < (4 if not nest else 12 * nside ** 2)).all()
    assert healpix_pixels(64, np.array([[0, 0, 1.], [0, 0, -1]])).tolist() == [0, 12 * 64 ** 2 - 4]


@pytest.mark.parametrize('nside', [1, 8, 2048])
def test_healpix_matches_reference_library(nside):
    for name in ('healpy', 'astropy_healpix.healpy'):
        try:
            vec2pix = importlib.import_module(name).vec2pix
            break
        except ImportError:
            continue
    else:
        pytest.skip('needs healpy or astropy-healpix')
    p = unit_vectors(200_000)
    for nest in (False, True):
        assert_array_equal(healpix_pixels(nside, p, nest), vec2pix(nside, *p.T, nest=nest))


def test_healpix_rejects_bad_nside():
    for nside, nest in ((0, False), (-4, False), (2.5, False), (6, True)):
        with pytest.raises(ValueError, match='nside'):
            healpix_weights(*closed_mesh(20), nside, nest=nest)


# ---------------------------------------------------------------- longitude-latitude lookup
def test_lonlat_lookup():
    lon, lat = np.array([-180, -90, 0, 30, 180.]), np.array([-90, -30, 0, 60, 90.])      # unequal cells
    i, j = (g.ravel() for g in np.meshgrid(range(4), range(4)))
    inside = lonlat_to_xyz((lon[i] + lon[i + 1]) / 2, (lat[j] + lat[j + 1]) / 2).T
    assert_array_equal(LonLatLocator(lon, lat)(inside), j * 4 + i)
    # periodic: the same cells, numbered from another first boundary
    shifted = LonLatLocator(np.array([0, 30, 180, 270, 360.]), lat)
    assert_array_equal(shifted(inside), j * 4 + np.array([2, 3, 0, 1])[i])


def test_lonlat_poles_and_seam_lose_nothing():
    poles = np.array([[0, 0, 1.], [0, 0, -1], [1e-17, -1e-17, 1], [-1e-200, -0., -1]])
    seam = lonlat_to_xyz([180, -180, np.nextafter(180, 0), np.nextafter(-180, 0), 0, 360, -1e-15], np.zeros(7)).T
    for lon in (LON, LON + 180, LON + 12.3, np.arange(0, 360.01, 0.1), np.linspace(0, 360, 361) - 1e-12):
        cell = LonLatLocator(lon, LAT)(np.concatenate([poles, seam]))
        assert (cell >= 0).all() and (cell < (len(lon) - 1) * 18).all()
        row = cell // (len(lon) - 1)
        assert_array_equal(row[:4], [17, 0, 17, 0])


def test_lonlat_areas():
    assert_allclose(LonLatLocator(LON, LAT).areas().sum(), SPHERE, rtol=1e-14)
    octant = LonLatLocator([0, 90], [0, 90])
    assert_allclose(octant.areas(), [np.pi / 2], rtol=1e-15)
    cap = LonLatLocator([0, 360], [90 - 1e-5, 90])                      # 1 m around the pole
    assert_allclose(cap.areas(), np.pi * np.radians(1e-5) ** 2, rtol=1e-9)


def test_lonlat_rejects_bad_axes():
    n, e = closed_mesh(20)
    for lon, lat, message in ((LON[::-1], LAT, 'grid_lon'), (LON, LAT[::-1], 'grid_lat'), ([0], LAT, 'grid_lon'),
                              ([0, 200, 400], LAT, '360'), (LON, [-91, 0, 90], '-90 and 90'),
                              (LON, [-90, np.nan, 90], 'grid_lat')):
        with pytest.raises(ValueError, match=message):
            lonlat_weights(n, e, lon, lat)


# ---------------------------------------------------------------- weights
@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('k', [0, 3, None])
def test_conservation_and_constants(target, k):
    nodes, elem = closed_mesh()
    w = TARGETS[target](nodes, elem, k=k)
    v = np.random.default_rng(1).uniform(-1, 3, elem.shape[1])
    assert_allclose(w.target_areas.sum(), SPHERE, rtol=1e-14)
    assert_allclose(w.source_areas.sum(), SPHERE, rtol=1e-13)
    # every triangle deposits exactly its own area
    assert_allclose(np.asarray(w.matrix.sum(axis=0)).ravel(), w.source_areas, rtol=1e-13)
    assert_array_equal(w.retained_samples, 4 ** w.k)
    total = v @ w.source_areas
    assert_allclose(np.nansum(w.apply(v).ravel() * w.sampled_area), total, rtol=1e-12)
    assert_allclose(w.apply(v, normalization='physical').ravel() @ w.target_areas, total, rtol=1e-12)
    ones = w.apply(np.ones(elem.shape[1])).ravel()
    assert_allclose(ones[w.sampled_area > 0], 1, rtol=1e-14)
    assert np.isnan(ones[w.sampled_area == 0]).all()


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('n', [60, 400, 3000])
def test_automatic_depth_reaches_every_cell(target, n):
    w = TARGETS[target](*closed_mesh(n))
    assert (w.sampled_area > 0).all()
    if target == 'lonlat':
        assert len(np.unique(w.k)) > 1                                  # deeper where meridians converge


def test_date_line_and_poles_need_no_special_treatment():
    """Turning the mesh by 90 degrees moves the seam to other triangles; the result only moves along."""
    nodes, elem = closed_mesh()
    turned = np.stack([-nodes[1], nodes[0], nodes[2]])
    v = np.random.default_rng(2).random(elem.shape[1])
    lon = np.linspace(-180, 180, 41)                                    # 90 degrees are 10 cells
    a = lonlat_weights(nodes, elem, lon, LAT, k=4).apply(v)
    b = lonlat_weights(turned, elem, lon, LAT, k=4).apply(v)
    assert_allclose(b, np.roll(a, 10, axis=1), rtol=1e-12)
    faces = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10]                      # base pixels one quarter turn west
    a = healpix_weights(nodes, elem, 8, nest=True, k=4).apply(v).reshape(12, -1)
    b = healpix_weights(turned, elem, 8, nest=True, k=4).apply(v).reshape(12, -1)
    assert_allclose(b, a[faces], rtol=1e-12)


def test_matches_planar_core_on_a_small_patch():
    """On a patch of 1 km at the equator, longitude and latitude are Cartesian coordinates."""
    rng = np.random.default_rng(3)
    xx, yy = np.meshgrid(np.linspace(0, .01, 9), np.linspace(0, .01, 9))
    p = np.stack([xx.ravel(), yy.ravel()]) + rng.uniform(-1e-4, 1e-4, (2, 81))
    i, j = (g.ravel() for g in np.meshgrid(range(8), range(8)))
    c = j * 9 + i
    elem = np.concatenate([[c, c + 1, c + 10], [c, c + 10, c + 9]], axis=1)
    gx, gy = np.linspace(.0012, .0091, 8), np.linspace(.0003, .0078, 7)      # partial coverage
    flat = grid_weights(p, elem, gx, gy, k=4)
    sphere = lonlat_weights(lonlat_to_xyz(*p), elem, gx, gy, k=4)
    steradians = np.radians(1) ** 2
    assert_allclose(sphere.matrix.toarray(), flat.matrix.toarray() * steradians, rtol=1e-6, atol=0)
    assert_allclose(sphere.target_areas, flat.target_areas * steradians, rtol=1e-6)
    assert_array_equal(sphere.retained_samples, flat.retained_samples)
    assert (sphere.retained_samples == 0).any()


def test_converges_to_the_exact_cell_means():
    """Exact triangle means of 1 + z in, exact cell means (sin a + sin b) / 2 + 1 as the reference."""
    lat = np.radians(LAT)
    exact = 1 + np.repeat((np.sin(lat[1:]) + np.sin(lat[:-1])) / 2, 36)
    errors = []
    for n in (200, 800, 3200):                                          # halves the mesh spacing twice
        nodes, elem = closed_mesh(n)
        v = 1 + mean_z(nodes.T[elem.T])
        w = lonlat_weights(nodes, elem, LON, LAT, k=3)
        assert_allclose(v @ w.source_areas, SPHERE, rtol=1e-12)         # checks mean_z itself
        errors.append(np.sqrt(w.target_areas @ (w.apply(v).ravel() - exact) ** 2 / SPHERE))
    # measured 1.8e-2, 2.8e-3, 5e-4: better than first order, as the cells average many triangles
    assert errors[0] > 4 * errors[1] > 16 * errors[2]
    assert errors[2] < 1e-3


def geodesic_overlaps(V, k, nside):
    """Overlap areas (pixel, triangle) from an independent subdivision: recursive great-circle
    midpoints and the exact spherical area of every child triangle."""
    B = np.zeros((12 * nside ** 2, len(V)))
    for i, t in enumerate(V):
        t = t[None]
        for _ in range(k):
            A, AB = t, t + np.roll(t, -1, axis=1)                       # corners 0 1 2, midpoints 01 12 20
            AB /= np.linalg.norm(AB, axis=2, keepdims=True)
            t = np.concatenate([np.stack([A[:, 0], AB[:, 0], AB[:, 2]], 1), np.stack([AB[:, 0], A[:, 1], AB[:, 1]], 1),
                                np.stack([AB[:, 2], AB[:, 1], A[:, 2]], 1), AB])
        c = t.mean(axis=1)
        pix = healpix_pixels(nside, c / np.linalg.norm(c, axis=1)[:, None])
        B[:, i] = np.bincount(pix, weights=spherical_triangle_areas(t), minlength=len(B))
    return B


@pytest.fixture(scope='module')
def overlaps():
    """A coarse mesh (60 nodes) and its overlap areas with the 192 pixels of nside 4."""
    nodes, elem = closed_mesh(60)
    reference = geodesic_overlaps(nodes.T[elem.T], 7, 4)
    assert_allclose(reference.sum(), SPHERE, rtol=1e-12)
    return nodes, elem, reference


def overlap_error(B, reference):
    return abs(B - reference).sum() / SPHERE


def test_converges_to_independent_overlap_areas(overlaps):
    nodes, elem, reference = overlaps
    errors = [overlap_error(healpix_weights(nodes, elem, 4, k=k).matrix.toarray(), reference) for k in (1, 3, 5)]
    # measured 0.44, 0.054, 0.0064: about 2^(-1.5 k), the geometric convergence seen in the plane
    assert errors[0] > 4 * errors[1] > 16 * errors[2]
    assert errors[2] < 0.01


def test_list_based_weights(overlaps):
    """Right areas (all were 0 up to rounding before the fix) and the sampling error of the core."""
    nodes, elem, reference = overlaps
    weights, area_map = T2H.calculate_spherical_weights(nodes, elem, 4, k_subdivide=2, n_processes=1)
    B = np.zeros_like(reference)
    for e, entries in weights:
        for pix, area in entries:
            B[pix, e] += area
    core = healpix_weights(nodes, elem, 4, k=2)
    assert_allclose(area_map.sum(), SPHERE, rtol=1e-12)
    assert_allclose(B.sum(axis=0), core.source_areas, rtol=1e-12)
    assert_allclose(overlap_error(B, reference), overlap_error(core.matrix.toarray(), reference), rtol=0.05)
    field = 10 + nodes[2]
    q = T2H.apply_spherical_weights(weights, area_map, elem, field, n_processes=1)
    assert_allclose(np.nansum(q * area_map), element_values_from_nodes(field, elem) @ core.source_areas, rtol=1e-12)


def test_open_mesh_leaves_uncovered_cells_empty():
    nodes, elem = closed_mesh(2000)
    ocean = elem[:, nodes[2][elem].mean(axis=0) < 0.3]                  # "land" north of 17 N
    w = healpix_weights(nodes, ocean, 8)
    q = w.apply(np.full(ocean.shape[1], 35.))
    assert 0 < np.isnan(q).sum() < len(q)
    assert_allclose(q[~np.isnan(q)], 35, rtol=1e-14)                    # no dilution in coastal cells
    assert_allclose(w.sampled_area.sum(), w.source_areas.sum(), rtol=1e-12)


def test_regional_grid_keeps_only_its_part():
    nodes, elem = closed_mesh(500)
    w = lonlat_weights(nodes, elem, np.linspace(170, 200, 7), np.linspace(50, 70, 6), k=5)      # across the date line
    assert_allclose(w.sampled_area.sum(), w.target_areas.sum(), rtol=5e-3)
    assert (w.retained_samples == 0).sum() > 0.9 * elem.shape[1]


def test_input_conventions():
    nodes, elem = closed_mesh(100)
    ref = healpix_weights(nodes, elem, 4)
    assert_allclose(healpix_weights(6371. * nodes, elem, 4).matrix.toarray(), ref.matrix.toarray(), rtol=1e-12)
    scaled = healpix_weights(nodes, elem, 4, elem_area=2 * ref.source_areas)
    assert_allclose(scaled.matrix.toarray(), 2 * ref.matrix.toarray(), rtol=1e-13)
    several = np.random.default_rng(0).random((elem.shape[1], 3))
    assert ref.apply(several).shape == (192, 3)
    assert lonlat_weights(nodes, elem, LON, LAT).apply(several).shape == (18, 36, 3)
    with pytest.raises(ValueError, match='lonlat_to_xyz'):
        healpix_weights(np.zeros((2, 5)), elem, 4)
    with pytest.raises(ValueError, match='elem'):
        healpix_weights(nodes, elem.T, 4)
    for shift in (1, -1):                                               # FESOM files count from 1
        with pytest.raises(ValueError, match='from 0'):
            healpix_weights(nodes, elem + shift, 4)
    broken = nodes.copy()
    broken[:, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        healpix_weights(broken, elem, 4)


@pytest.mark.parametrize('target', TARGETS)
def test_bit_identical_for_any_number_of_workers(target):
    nodes, elem = closed_mesh()
    serial = TARGETS[target](nodes, elem)
    parallel = [dict(workers=2), dict(workers=3, chunk_samples=500), dict(workers=8)]
    if target == 'lonlat':
        parallel.append(dict(workers=2, executor='process'))
    for kw in parallel:
        w = TARGETS[target](nodes, elem, **kw)
        for name in ('indptr', 'indices', 'data'):
            assert_array_equal(getattr(w.matrix, name), getattr(serial.matrix, name))


def test_locators_pickle():
    p = unit_vectors(1000)
    for loc in (HealpixLocator(16), HealpixLocator(16, nest=True), LonLatLocator(LON, LAT)):
        assert_array_equal(pickle.loads(pickle.dumps(loc))(p), loc(p))


# ---------------------------------------------------------------- one-call function
def test_conservative_interp_spherical_tri2healpix():
    nodes, elem = closed_mesh(300)
    field = 10 + nodes[2]
    v = element_values_from_nodes(field, elem)
    w = healpix_weights(nodes, elem, 8, k=3)
    q = conservative_interp_spherical_tri2healpix(nodes, elem, field, 8)
    assert_array_equal(q, w.apply(v))
    assert_array_equal(q, conservative_interp_spherical_tri2healpix(nodes, elem, field, 8, n_processes=3))
    assert_array_equal(q, conservative_interp_spherical_tri2healpix(nodes, elem, None, 8, elem_values=v))
    assert_allclose(q @ w.sampled_area, v @ w.source_areas, rtol=1e-12)
    nested = conservative_interp_spherical_tri2healpix(nodes, elem, field, 8, nest=True)
    centres = healpix_points(8, np.arange(768), .5, .5)
    assert_allclose(nested, q[healpix_pixels(8, centres)], rtol=1e-13)
    physical = conservative_interp_spherical_tri2healpix(nodes, elem, field, 8, normalization='physical')
    assert_allclose(physical.sum() * SPHERE / 768, v @ w.source_areas, rtol=1e-12)
