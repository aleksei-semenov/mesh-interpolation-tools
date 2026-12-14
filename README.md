# Mesh Interpolation Tools

Conservative interpolation routines for mapping fields between triangular meshes, structured grids, and HEALPix spherical grids.
This package is designed for geophysical and climate applications where flux conservation is essential.

---

## Features

* **Triangular → Regular grid** (`tri2reg`)
* **Triangular → Arbitrary rectangular grid** (`tri2arb`)
* **Triangular → Triangular mesh** (`tri2tri`)
* **Spherical triangular mesh → HEALPix** (`healpix_weights`, `tri2healpix`)
* **Spherical triangular mesh → longitude–latitude grid** (`lonlat_weights`)

All methods conserve integrals of the interpolated field.

---

## Installation

Install directly from GitHub:

```powershell
pip install "git+https://github.com/aleksei-semenov/mesh_interpolation_tools.git"
```

All interpolation functions, including HEALPix, need only NumPy, SciPy and Matplotlib and
run on Windows, Linux and macOS.

Optional extras:

```powershell
pip install "mesh-interpolation-tools[healpix] @ git+https://github.com/aleksei-semenov/mesh_interpolation_tools.git"  # healpy, e.g. to plot HEALPix maps
pip install "mesh-interpolation-tools[jax] @ git+https://github.com/aleksei-semenov/mesh_interpolation_tools.git"      # + JAX version
```

> `healpy` and the JAX version, which uses it, are not available on Windows (no wheels).

For development (editable install):

```powershell
git clone https://github.com/aleksei-semenov/mesh_interpolation_tools.git
cd mesh_interpolation_tools
pip install -e ".[dev]"
```

### Building and publishing

```powershell
python -m build          # creates dist/*.whl and dist/*.tar.gz
twine check dist/*
twine upload --repository testpypi dist/*   # try TestPyPI first
twine upload dist/*                          # then real PyPI
```

After uploading to PyPI, users can simply `pip install mesh-interpolation-tools`.

---

## Usage

### 1. Triangular → Regular grid

```python
import numpy as np
from mesh_interpolation_tools.tri2reg import tri2reg

# Example triangular mesh (nodes, elements, field)
nodes = np.random.rand(2, 10)
elem = np.array([[0, 1, 2], [2, 3, 4]]).T
field = np.random.rand(10)

# Structured grid axes
grid_x = np.linspace(0, 1, 50)
grid_y = np.linspace(0, 1, 50)

grid_x, grid_y, heatmap = tri2reg(nodes, elem, field, grid_x, grid_y)
```

---

### 2. Triangular → Arbitrary grid

```python
from mesh_interpolation_tools.tri2arb import tri2arb

grid_x = np.array([0, 0.1, 0.4, 1.0])  # non-uniform
grid_y = np.array([0, 0.2, 0.5, 1.0])

grid_x, grid_y, heatmap = tri2arb(nodes, elem, field, grid_x, grid_y)
```

---

### 3. Triangular → Triangular mesh

```python
from mesh_interpolation_tools.tri2tri import conservative_interp_tri2tri

field_tgt = conservative_interp_tri2tri(nodes, elem, field, nodes, elem)
```

`tri2tri` subdivides the *source* triangles and locates every child centroid in
the target triangulation, so the source integral is transferred exactly.

---

### Options: reconstruction and normalization

The planar functions (`tri2reg`, `tri2arb`, `conservative_interp_tri2tri`) accept

* `reconstruction='constant' | 'linear' | 'quadratic'`: the value each child
  centroid carries. `'constant'` (default) is the element average. `'linear'`
  and `'quadratic'` are mean-preserving least-squares reconstructions from
  neighbouring element averages (see `mesh_interpolation_tools.reconstruction`).
  All three conserve the integral exactly.
* `normalization='sampled' | 'physical'`: divide each target cell by its sampled
  area (default; constants are reproduced exactly) or by its geometric area (the
  physical integral is conserved exactly).
* `elem_values=...`: remap given element averages instead of node values.

```python
grid_x, grid_y, heatmap = tri2reg(nodes, elem, field, grid_x, grid_y,
                                  reconstruction='linear', normalization='physical')
```

---

### Weights: compute once, apply to many fields

The functions above build their weights with a vectorised core that stores them as
a sparse matrix (`mesh_interpolation_tools.weights`). Use it directly when the same
mesh pair is remapped repeatedly, e.g. for many time steps:

```python
from mesh_interpolation_tools import grid_weights, triangle_weights

w = grid_weights(nodes, elem, grid_x, grid_y)            # automatic depth k per triangle
# w = grid_weights(nodes, elem, grid_x, grid_y, k=5)     # or a fixed depth
q = w.apply(elem_values)                                 # (ny, nx); elem_values: (M,) or (M, n_fields)
q_phys = w.apply(elem_values, normalization='physical')
w_tri = triangle_weights(nodes_src, elem_src, nodes_tgt, elem_tgt, k=3, reconstruction='quadratic')
```

Memory grows with the number of (target cell, source triangle) pairs, not with the
number of children: a 128 × 128 lattice (32 768 triangles) at k = 5, i.e. 33.5 million
children, gives a 1.5 MB weight matrix and needs about 12 MB while it is built
(the children are processed in chunks of 120 000, `chunk_samples=`). For large meshes,
allow about 150 bytes per source triangle for the build when source and target have a
similar resolution: 3 million nodes to 3 million HEALPix pixels need about 0.9 GB.

For `'linear'` and `'quadratic'` reconstructions the least-squares fit depends only on
the mesh, so its coefficients are a linear operator of the element values.
`w.operator()` folds fit, sub-cell moments and mean correction into one sparse
remapping matrix R (built once on the first `apply`, then cached); every further
field, or a whole stack of fields, costs one sparse product `R @ elem_values`.

### Parallel execution

The weight construction runs in parallel with `workers=` (`n_processes=` in `tri2reg`,
`tri2arb` and `conservative_interp_tri2tri`):

```python
w = grid_weights(nodes, elem, grid_x, grid_y, k=5, workers=4)      # 4 threads
w = grid_weights(nodes, elem, grid_x, grid_y, k=5, workers=-1)     # all logical CPUs
grid_x, grid_y, heatmap = tri2reg(nodes, elem, field, grid_x, grid_y, n_processes=4)
```

The source triangles are split into contiguous patches with equal numbers of children.
Every matrix entry belongs to one source triangle, so the patches are simply
concatenated, and **the weights are bit-identical for any number of workers**. The
default `executor='thread'` is fast because NumPy releases the GIL in the heavy
operations. `executor='process'` uses separate processes; it needs an
`if __name__ == "__main__":` guard in scripts on Windows and macOS, and is slower for
moderate meshes because each process has to start up. Each worker holds one chunk of
children at a time. Applying the weights is a single sparse product of a few
milliseconds, limited by memory bandwidth, so it is not threaded. Pass many fields at
once as an (M, F) array.
The spherical functions below take the same arguments.

---

### 4. Spherical triangular mesh → HEALPix or longitude–latitude grid

```python
import numpy as np
from mesh_interpolation_tools import healpix_weights, lonlat_to_xyz, lonlat_weights
from mesh_interpolation_tools.reconstruction import element_values_from_nodes

nodes = lonlat_to_xyz(lon, lat)                          # degrees; degrees=False for radians
elem_values = element_values_from_nodes(field, elem)     # or values given on the triangles

w = healpix_weights(nodes, elem, nside=256, nest=True)   # RING order without nest=True
q = w.apply(elem_values)                                 # (12 * nside**2,)

w = lonlat_weights(nodes, elem, np.linspace(-180, 180, 1441), np.linspace(-90, 90, 721))
q = w.apply(elem_values)                                 # (720, 1440)
```

`nodes` are Cartesian coordinates (3, N); `elem` (3, M) holds node indices that start at 0
(subtract 1 from FESOM files). `Weights.apply`, `workers=` and `k=` work as for planar meshes.

* The children of every triangle sum to its exact spherical area, so the integral is
  conserved for every mesh and depth. All areas are in steradians.
* Only points are located in the target, never edges. Triangles may cross the date line or
  contain a pole, and no HEALPix pixel boundaries are needed.
* Cells that the mesh does not cover, such as land in an ocean mesh, are NaN.
* Longitude–latitude cells become very narrow at the poles. The automatic depth follows
  them up to `max_k=6`; beyond that, single cells next to a pole can stay empty.
* The source field is constant on every triangle; linear and quadratic reconstructions are
  available for planar meshes only.

For one field on HEALPix there is also a single call:

```python
from mesh_interpolation_tools import conservative_interp_spherical_tri2healpix

healpix_map = conservative_interp_spherical_tri2healpix(nodes, elem, field, nside=32)
```

> Until December 2026 `tri2healpix` used wrong triangle areas (zero up to rounding).
> Please recompute HEALPix maps made with earlier versions.

---

## Examples

Interactive Jupyter notebooks are available in the [`examples/`](./examples) folder:

* `tri2reg_example.ipynb` – triangular → regular grid
* `tri2arb_example.ipynb` – triangular → arbitrary rectangular grid
* `tri2tri_example.ipynb` – triangular → triangular mesh
* `tri2healpix_example.ipynb` – spherical triangular mesh → HEALPix

To run:

```powershell
cd examples
jupyter notebook
```

---

## Tests

Smoke tests are in the `tests/` folder. To run:

```powershell
pytest
```