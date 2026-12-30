"""Write an ember grid as a multizone SU2 ``.su2`` mesh for a turbomachinery run.

Each row of :attr:`ember.grid.Grid.rows` becomes one SU2 zone, written in
order from inlet to outlet as an ``IZONE=`` section of a single file. The
blocks of a row are merged into one unstructured mesh, with its boundary
markers, by :mod:`ember.plugins.su2._zone`.

Every row needs a periodic pair: SU2 finds the spanwise sections of its
turbomachinery boundaries from the nodes they share with the first of the
zone's periodic markers. The wall nodes next to the periodic boundary are moved
slightly in the coordinates written, so that SU2's wall normals agree across
the pair; see :mod:`ember.plugins.su2._periodic`.

SU2's turbomachinery code takes the machine axis as ``z``. ember's is ``x``,
with ``theta = atan2(-z, y)``. The mesh is therefore written in SU2
coordinates ``(X, Y, Z) = (y, -z, x)`` (see :func:`to_su2`). SU2's angle
``atan2(Y, X)`` is then ember's ``theta``, so a tangential velocity, a flow
angle and a rotation rate about the axis carry the same sign in both. The map
is a reflection; the hexahedra are flipped to positive volume as usual.
"""

import numpy as np

from ember.plugins.su2._zone import grid_zones

# SU2 element type codes (VTK numbering).
_QUAD, _HEXA = 9, 12


def to_su2(x, y, z):
    """ember Cartesian components to SU2's ``(X, Y, Z) = (y, -z, x)``.

    Applies to coordinates and to the components of any vector.
    """
    return y, -z, x


def from_su2(X, Y, Z):
    """SU2 Cartesian components back to ember's ``(x, y, z)``."""
    return Z, X, -Y


def turbo_markers(zones):
    """The inflow and outflow marker of each zone, as ``[(inflow, outflow)]``.

    The first zone's inflow is the inlet and the last zone's outflow is the
    outlet; between zones, each pair of facing mixing patches joins them.

    Raises
    ------
    ValueError
        If the zones are not joined in a chain from inlet to outlet.
    """
    nz = len(zones)
    out = []
    for iz, zone in enumerate(zones):
        inflow = "inlet" if iz == 0 else f"mix_in_{iz}"
        outflow = "outlet" if iz == nz - 1 else f"mix_out_{iz}"
        for name in (inflow, outflow):
            if name not in zone.markers:
                raise ValueError(
                    f"Zone {iz} of {nz} has no marker {name}: the rows must "
                    "run from an inlet through mixing planes to an outlet"
                )
        out.append((inflow, outflow))
    return out


def su2_coords(zone):
    """The point coordinates SU2 is given for a zone, in SU2's frame."""
    return to_su2(*zone.su2_xyz.T)


def _write_zone(f, zone, nz):
    if nz > 1:
        f.write(f"IZONE= {zone.iz + 1}\n")
    hexes, n = zone.hexes, zone.n_point
    f.write("NDIME= 3\n")
    f.write(f"NELEM= {len(hexes)}\n")
    np.savetxt(
        f,
        np.column_stack([np.full(len(hexes), _HEXA), hexes, np.arange(len(hexes))]),
        fmt="%d",
    )
    f.write(f"NPOIN= {n}\n")
    # Full precision: SU2 pairs periodic nodes to an absolute 1e-6.
    np.savetxt(
        f,
        np.column_stack([*su2_coords(zone), np.arange(n)]),
        fmt="%.15e %.15e %.15e %d",
    )
    f.write(f"NMARK= {len(zone.markers)}\n")
    for tag, q in zone.markers.items():
        f.write(f"MARKER_TAG= {tag}\n")
        f.write(f"MARKER_ELEMS= {len(q)}\n")
        np.savetxt(f, np.column_stack([np.full(len(q), _QUAD), q]), fmt="%d")
    return list(zone.markers)


def write_su2_mesh(grid, path, zones=None):
    """Write ``grid`` to ``path`` as a multizone SU2 mesh.

    Returns the marker names of each zone, as a list of lists. ``zones`` is
    the grid's :func:`~ember.plugins.su2._zone.grid_zones`, if already made.

    Raises
    ------
    ValueError
        For a patch that cannot be written, a zone without its periodic pair,
        or rows not joined from inlet to outlet.
    """
    zones = grid_zones(grid) if zones is None else zones
    turbo_markers(zones)  # check the chain before writing anything
    nz = len(zones)
    with open(path, "w") as f:
        # SU2's reader stops at the first IZONE= of a one-zone mesh, so a
        # single zone is written as a plain mesh.
        if nz > 1:
            f.write(f"NZONE= {nz}\n")
        return [_write_zone(f, zone, nz) for zone in zones]
