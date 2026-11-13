# ember-cfd-su2

SU2 plugin for EMBER CFD. Writes an ember grid as an SU2 mesh and config, runs
`SU2_CFD` as a subprocess, and reads the solution and history back.

Every run uses SU2's multizone turbomachinery path: one zone per row of
`grid.rows`, Giles boundaries at the inlet and outlet, and a Giles mixing plane
between rows. Rows may rotate (`block.Omega`, a rotating frame about the axis).

Status: spike. Limits, each refused with an error:

* one block per row;
* every row periodic on its two k faces (SU2 finds the spanwise sections from
  the periodic markers);
* outlet static pressure uniform along the span, unless set by ember's radial
  equilibrium adjustment (below);
* only inlet, outlet, mixing and periodic patches, each covering a whole face.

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

Open: in a rotating zone SU2's rms energy residual levels off (about -0.7 in
log10 on the test duct) while the density residual converges. The pooled
energy residual ember reads therefore stays high on rotating runs.
