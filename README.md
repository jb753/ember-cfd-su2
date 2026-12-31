# ember-cfd-su2

[SU2](https://su2code.github.io) plugin for
[EMBER CFD](https://github.com/jb753/ember). Writes an ember grid as an SU2 mesh
and config, runs `SU2_CFD` as a subprocess, and reads the solution and history
back.

## Install

```bash
pip install git+https://github.com/jb753/ember-cfd-su2@v0.1.0
```

SU2 is not included. The plugin is tested with SU2 v8.5.0. Cases with wall
functions, which are on by default, also need the fixes in
`patches/su2-v8.5.0.patch`: without them a multi-row turbine can diverge in its
first few steps. To build SU2 with them, and with OpenMP:

```bash
git clone --depth 1 --branch v8.5.0 https://github.com/su2code/SU2
git clone https://github.com/jb753/ember-cfd-su2
cd SU2
git apply ../ember-cfd-su2/patches/su2-v8.5.0.patch
./meson.py setup build --buildtype=release --prefix=$PWD/install \
    -Dwith-mpi=disabled -Dwith-omp=true
./ninja -C build install
```

This puts `SU2_CFD` in `install/bin`.

## Usage

`SU2Solver` has the same interface as ember's own solver:

```python
import ember.cases
from ember.plugins.su2 import SU2Solver

grid = ember.cases.build_duct_grid(
    ncell=12000, nj=17, nk=17, side=0.01, periodic_k="full"
)
solver = SU2Solver(executable="/path/to/SU2_CFD", n_threads=4, n_step=300)
hist = solver.run(grid, "rundir")   # grid is updated in place with the solution
```

SU2 starts from the flow already on the grid, and its files are kept in the
directory given to `run`. If it diverges, `hist.diverged` is set and `grid` is
left as it was. `solver.soft()` lowers the CFL number for a poor initial guess.

The other settings are `cfl`, `inviscid`, `wall_function` and `limiter`; see the
docstring of `SU2Solver`.

With wall functions, keep the first cell's y+ below about 200. SU2 solves for y+
to an absolute tolerance of 1e-12, which rounding error can exceed when y+ is
large: the solve then fails at some wall nodes, `log.txt` says "Computation of
wall coefficients (y+) did not converge", and the residuals level off. On the
duct above it is clean at a y+ of 150 and fails at 400.

## What it can run

Every run uses SU2's multizone turbomachinery path: one zone per row of
`grid.rows`, Giles boundaries at the inlet and outlet, and a Giles mixing plane
between rows. Rows may rotate (`block.Omega`, a rotating frame about the axis).

This is an early version. Limits, each refused with an error:

* only inlet, outlet, mixing, periodic and rotating patches, and a wall must
  either turn with its row or stand still (a casing over rotor tips);
* one inlet and one outlet patch, and every row periodic in the pitch;
* outlet static pressure uniform along the span, unless set by ember's radial
  equilibrium adjustment (below).

Blocks: a row may have any number of blocks. Those joined by ember's periodic
patches with no angle between them are merged into one unstructured zone, so
O-H meshes work; patches one pitch apart become SU2's periodic pair, which may
cover parts of faces and be stepped. See `_zone.py`.

Inlet: a uniform inlet is a Giles boundary. An inlet whose stagnation state or
flow angles vary along the span is an ordinary SU2 `MARKER_INLET` reading a
per-node profile file (`inlet_0.dat`), which still serves as the turbo inflow
but is not non-reflecting.

Outlet: with `outlet.set_adjustment()` the outlet is SU2's Giles
`RADIAL_EQUILIBRIUM` boundary. **The pressure given to `outlet.set_P` is held
at mid-span in SU2, but at the hub in ember.** With swirl at the exit the same
value therefore gives a lower back pressure in SU2, and more flow or a higher
pressure ratio. The plugin does not convert it, as the difference depends on
the swirl in the solution. To match an ember solution, give SU2 the mid-span
pressure from it:

```python
P = outlet.P[0]                    # after ember's run, hub to casing
outlet.set_P(P[P.shape[0] // 2, 0])
```

ember's relaxation factor `rf` is not used.

Wall time: the history's `time` counts from the start of SU2's march, so it
leaves out reading the mesh and setting up.

## Notes on the mesh

SU2's turbomachinery code takes the machine axis as z, so the mesh is written
in SU2 axes (X, Y, Z) = (y, -z, x); see `_mesh.py`.

Periodic wall edges: SU2 builds each wall node's normal from the wall faces
on its own side of a periodic boundary and applies the wall condition after
combining the periodic pair. Where a hub or casing curves across the periodic
boundary, the two copies of an edge node get normals tilted opposite ways, and
in a rotating zone the wall's pressure work `p Vg.n` cannot balance at both:
the energy residual levels off. The plugin therefore moves the first wall node
off each periodic edge, in the mesh it writes only, until the two copies'
moments of wall area about the axis agree (`_periodic.py`). The moves are of
order `r dtheta^2 / 2`; ember's grid is not changed.

## Tests

```bash
uv run pytest
```

The tests use a stand-in for SU2, `tests/_mock_su2.py`, so they need no build of
it.
