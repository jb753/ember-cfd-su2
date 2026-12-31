# ember-cfd-su2

SU2 plugin for EMBER CFD. Writes an ember grid as an SU2 mesh and config, runs
`SU2_CFD` as a subprocess, and reads the solution and history back.

Every run uses SU2's multizone turbomachinery path: one zone per row of
`grid.rows`, Giles boundaries at the inlet and outlet, and a Giles mixing plane
between rows. Rows may rotate (`block.Omega`, a rotating frame about the axis).

Status: spike. Limits, each refused with an error:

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

SU2 itself: cases with wall functions need the fixes in
`patches/su2-v8.5.0.patch`, applied to SU2 v8.5.0 with `git apply`. Without
them a multi-row turbine can diverge in its first few steps.

Wall time: the history's `time` counts from the start of SU2's march, so it
leaves out reading the mesh and setting up.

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
