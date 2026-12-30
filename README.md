# ember-cfd-su2

SU2 plugin for EMBER CFD. Writes an ember grid as an SU2 mesh and config, runs
`SU2_CFD` as a subprocess, and reads the solution and history back.

Every run uses SU2's multizone turbomachinery path: one zone per row of
`grid.rows`, Giles boundaries at the inlet and outlet, and a Giles mixing plane
between rows. Rows may rotate (`block.Omega`, a rotating frame about the axis).

Status: spike. Limits, each refused with an error:

* only inlet, outlet, mixing and periodic patches; so no tip gap under a
  stationary casing yet, which needs a rotating patch;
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
`RADIAL_EQUILIBRIUM` boundary. SU2 anchors the pressure at its middle spanwise
section, ember at the hub, so the plugin converts ember's hub pressure to a
mid-span one using the swirl in the grid's flow at the start of the run. The
hub pressure is therefore exact only once the swirl stops changing: starting
from a flow with no swirl, the first run lands the hub low and a second run
corrects it. ember's relaxation factor `rf` is not used.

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
