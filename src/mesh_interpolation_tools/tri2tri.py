import numpy as np
from matplotlib.tri import Triangulation
from .reconstruction import element_values_from_nodes, sample_values
from .weights import triangle_weights
import matplotlib.pyplot as plt
import math
from scipy.spatial import Delaunay
from multiprocessing import Pool, cpu_count
from functools import partial

# --------------------------------
# Geometry helpers
# --------------------------------
def triangle_area(vertices):
    a, b, c = vertices
    return 0.5 * abs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]))

def subdivide_triangle_iterative(triangle, k):
    """Subdivide triangle into 4^k smaller ones, return centroids."""
    triangles = [triangle.copy()]
    for _ in range(k):
        new_tris = []
        for tri in triangles:
            A, B, C = tri
            AB = (A + B) / 2
            BC = (B + C) / 2
            CA = (C + A) / 2
            new_tris.extend([
                np.array([A, AB, CA]),
                np.array([AB, B, BC]),
                np.array([CA, BC, C]),
                np.array([AB, BC, CA]),
            ])
        triangles = new_tris
    return [np.mean(t, axis=0) for t in triangles]

def compute_required_subdivisions(triangle_vertices, target_size, min_k=0, max_k=6):
    """Choose subdivision depth based on triangle size relative to target size."""
    edges = [
        np.linalg.norm(triangle_vertices[0] - triangle_vertices[1]),
        np.linalg.norm(triangle_vertices[1] - triangle_vertices[2]),
        np.linalg.norm(triangle_vertices[2] - triangle_vertices[0]),
    ]
    tri_diam = max(edges)
    EPS = 1e-12
    if tri_diam < EPS:
        return min_k
    ratio = tri_diam / (0.5 * target_size)
    if ratio <= 1.0:
        return min_k
    ratio = min(ratio, 2.0 ** max_k)
    return int(max(min_k, min(max_k, math.ceil(math.log2(ratio)))))

# --------------------------------
# Point location in source mesh
# --------------------------------
def point_in_triangle(pt, tri):
    """Check if point lies in triangle using barycentric coordinates."""
    A, B, C = tri
    v0 = C - A
    v1 = B - A
    v2 = pt - A
    dot00 = np.dot(v0, v0)
    dot01 = np.dot(v0, v1)
    dot02 = np.dot(v0, v2)
    dot11 = np.dot(v1, v1)
    dot12 = np.dot(v1, v2)

    invDenom = 1.0 / (dot00 * dot11 - dot01 * dot01 + 1e-14)
    u = (dot11 * dot02 - dot01 * dot12) * invDenom
    v = (dot00 * dot12 - dot01 * dot02) * invDenom
    return (u >= 0) and (v >= 0) and (u + v <= 1)

def interpolate_from_source(pt, source_triangles, source_values):
    """Find which source triangle contains pt and return its value."""
    for i, tri in enumerate(source_triangles):
        if point_in_triangle(pt, tri):
            return source_values[i]
    return np.nan  # outside domain

# --------------------------------
# Weight calculation for triangle-to-triangle interpolation
# --------------------------------

def _source_children(args):
    """Child centroids of one source triangle (package midpoint subdivision)."""
    s_idx, tri_vertices, k_subdivide = args
    return s_idx, np.asarray(subdivide_triangle_iterative(tri_vertices, k_subdivide))


def calculate_tri2tri_weights(nodes_src, elem_src, nodes_tgt, elem_tgt,
                              k_subdivide=3, n_processes=None, reconstruction='constant'):
    """
    Calculate conservative weights from a source to a target triangular mesh.

    Every *source* triangle is subdivided into 4**k_subdivide children of equal
    area; each child centroid is located in the target triangulation and deposits
    its child area there. Every retained child therefore carries exactly its share
    of the source area, so the remapped integral equals the source integral (see
    ``apply_tri2tri_weights`` for the two normalizations). Children whose centroid
    lies outside the target mesh are dropped.

    Parameters
    ----------
    nodes_src : (2, Nsrc) array
    elem_src  : (3, Msrc) array
    nodes_tgt : (2, Ntgt) array
    elem_tgt  : (3, Mtgt) array
        Target triangulation; must be valid (non-overlapping, non-degenerate).
    k_subdivide : int
        Subdivision depth of each source triangle.
    n_processes : int, optional
        Number of processes for the subdivision. Defaults to CPU count.
    reconstruction : {'constant', 'linear', 'quadratic'}, optional
        For non-constant reconstructions every tuple also stores the child
        centroid (x, y).

    Returns
    -------
    weights : list of tuples
        (target_element_index, source_element_index, child_area), or
        (target_element_index, source_element_index, child_area, x, y)
    target_areas : array
        Area of each target element
    """
    source_triangles = [nodes_src[:, tri].T for tri in elem_src.T]
    source_areas = np.array([triangle_area(tri) for tri in source_triangles])
    target_areas = np.array([triangle_area(nodes_tgt[:, tri].T) for tri in elem_tgt.T])
    finder = Triangulation(nodes_tgt[0], nodes_tgt[1], np.asarray(elem_tgt).T).get_trifinder()

    args = [(s_idx, tri, k_subdivide) for s_idx, tri in enumerate(source_triangles)]
    if n_processes is None:
        n_processes = cpu_count()
    n_processes = min(n_processes, len(args))
    if n_processes > 1:
        with Pool(processes=n_processes) as pool:
            results = pool.map(_source_children, args)
    else:
        results = map(_source_children, args)

    store_points = reconstruction != 'constant'
    weights = []
    for s_idx, centroids in results:
        sub_area = source_areas[s_idx] / len(centroids)
        tgt = finder(centroids[:, 0], centroids[:, 1])
        for t_idx, (x, y) in zip(tgt, centroids):
            if t_idx < 0:
                continue
            if store_points:
                weights.append((int(t_idx), s_idx, sub_area, x, y))
            else:
                weights.append((int(t_idx), s_idx, sub_area))
    return weights, target_areas

# --------------------------------
# Interpolation function for triangle-to-triangle
# --------------------------------

def apply_tri2tri_weights(weights, source_values, target_areas, n_processes=None, *,
                          reconstruction='constant', nodes_src=None, elem_src=None,
                          normalization='sampled'):
    """
    Apply precomputed interpolation weights to interpolate field values.

    Parameters
    ----------
    weights : list of tuples
        Precomputed weights from calculate_tri2tri_weights
    source_values : array
        Average value of each source element
    target_areas : array
        Area of each target element
    n_processes : int, optional
        Number of processes for parallelization (constant reconstruction only)
    reconstruction : {'constant', 'linear', 'quadratic'}, optional
        Mean-preserving reconstruction evaluated at the child centroids; needs
        ``nodes_src``, ``elem_src`` and weights computed with the same setting.
    normalization : {'sampled', 'physical'}, optional
        'sampled' (default): divide by the sampled area W_t of each target
        element; constants are reproduced exactly, sum(q * W) equals the source
        integral, and unsampled targets are NaN. 'physical': divide by the target
        element area; sum(q * target_areas) equals the source integral exactly.

    Returns
    -------
    field_tgt : array
        Interpolated values for target elements
    """
    if normalization not in ('sampled', 'physical'):
        raise ValueError("normalization must be 'sampled' or 'physical'")
    n_target = len(target_areas)
    source_values = np.asarray(source_values, dtype=float)
    field_tgt = np.zeros(n_target)
    area_covered = np.zeros(n_target)
    if reconstruction != 'constant':
        if len(weights):
            w = np.asarray(weights, dtype=float)
            q = sample_values(w, source_values, reconstruction, nodes_src, elem_src,
                              parent_column=1, has_points=w.shape[1] == 5)
            t = w[:, 0].astype(int)
            np.add.at(field_tgt, t, w[:, 2] * q)
            np.add.at(area_covered, t, w[:, 2])
    else:
        if n_processes is None:
            n_processes = cpu_count()
        n_processes = max(1, min(n_processes, len(weights)))
        if n_processes > 1:
            chunk_size = len(weights) // n_processes + 1
            weight_chunks = [weights[i:i + chunk_size] for i in range(0, len(weights), chunk_size)]
            with Pool(processes=n_processes) as pool:
                results = pool.map(partial(_process_tri2tri_weights_chunk,
                                           source_values=source_values, n_target=n_target),
                                   weight_chunks)
        else:
            results = [_process_tri2tri_weights_chunk(weights, source_values, n_target)]
        for field_tgt_chunk, area_chunk in results:
            field_tgt += field_tgt_chunk
            area_covered += area_chunk

    if normalization == 'physical':
        return field_tgt / np.asarray(target_areas, dtype=float)
    mask = area_covered > 0
    field_tgt[mask] /= area_covered[mask]
    field_tgt[~mask] = np.nan
    return field_tgt

def _process_tri2tri_weights_chunk(weight_chunk, source_values, n_target):
    """Process a chunk of weights to calculate target field contributions."""
    field_tgt_chunk = np.zeros(n_target)
    area_chunk = np.zeros(n_target)

    for entry in weight_chunk:
        tgt_idx, src_idx, weight = entry[0], entry[1], entry[2]
        field_tgt_chunk[tgt_idx] += source_values[src_idx] * weight
        area_chunk[tgt_idx] += weight

    return field_tgt_chunk, area_chunk

# --------------------------------
# Combined function for triangle-to-triangle interpolation
# --------------------------------

def conservative_interp_tri2tri(nodes_src, elem_src, field_src,
                                nodes_tgt, elem_tgt,
                                k_subdivide=3, n_processes=None, *,
                                reconstruction='constant', normalization='sampled',
                                elem_values=None, executor='thread'):
    """
    Conservative interpolation from source triangular mesh to target triangular mesh.

    Parameters
    ----------
    nodes_src : (2, Nsrc) array
    elem_src  : (3, Msrc) array
    field_src : (Nsrc,) array
        Nodal values; element averages are the mean of the three nodal values.
    nodes_tgt : (2, Ntgt) array
    elem_tgt  : (3, Mtgt) array
    k_subdivide : int
        Subdivision depth of each source triangle
    n_processes : int, optional
        Workers of the vectorised sparse core (``mesh_interpolation_tools.weights``):
        None or 1 serial (default), -1 all logical CPUs, n > 1 that many. The weights
        are bit-identical for every value.
    executor : {'thread', 'process'}, optional
        Thread pool (default) or process pool for the weights; 'process' is not limited
        by the GIL but needs an ``if __name__ == "__main__":`` guard on Windows/macOS.
    reconstruction : {'constant', 'linear', 'quadratic'}, optional
        Sub-element reconstruction of the source field.
    normalization : {'sampled', 'physical'}, optional
        See ``apply_tri2tri_weights``.
    elem_values : (Msrc,) array, optional
        Element averages to remap instead of the mean of ``field_src``.

    Returns
    -------
    field_tgt : (Mtgt,) array of interpolated values per target triangle
    """
    if elem_values is None:
        source_values = element_values_from_nodes(field_src, elem_src)
    else:
        source_values = np.asarray(elem_values, dtype=float)

    # sparse, vectorised weights (weights.py); same result as
    # calculate_tri2tri_weights + apply_tri2tri_weights
    weights = triangle_weights(nodes_src, elem_src, nodes_tgt, elem_tgt, k=k_subdivide,
                               reconstruction=reconstruction, workers=n_processes,
                               executor=executor)
    return weights.apply(source_values, normalization=normalization, empty=np.nan)

# --------------------------------
# Example usage
# --------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Source mesh (random points → Delaunay triangulation)
    n_src_nodes = 50
    nodes_src = rng.random((2, n_src_nodes))
    tri_src = Delaunay(nodes_src.T)
    elem_src = tri_src.simplices.T

    # Target mesh (fewer points, coarser triangulation)
    n_tgt_nodes = 20
    nodes_tgt = rng.random((2, n_tgt_nodes))
    tri_tgt = Delaunay(nodes_tgt.T)
    elem_tgt = tri_tgt.simplices.T

    # Scalar field on source nodes
    x, y = nodes_src
    field_src = np.sin(2*np.pi*x) * np.cos(2*np.pi*y)

    # Interpolate with parallel processing
    field_tgt = conservative_interp_tri2tri(nodes_src, elem_src, field_src,
                                            nodes_tgt, elem_tgt, 
                                            k_subdivide=3, n_processes=4)

    # Plot
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.tripcolor(nodes_src[0], nodes_src[1], elem_src.T, field_src,
                  shading='flat', cmap='viridis')
    plt.title("Source triangular mesh")
    plt.colorbar()

    plt.subplot(1,2,2)
    plt.tripcolor(nodes_tgt[0], nodes_tgt[1], elem_tgt.T, field_tgt,
                  shading='flat', cmap='viridis')
    plt.title("Interpolated to target triangular mesh")
    plt.colorbar()

    plt.tight_layout()
    plt.show()