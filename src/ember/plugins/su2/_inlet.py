"""The inlet profile file, for an inlet that varies along the span.

SU2's Giles inlet takes one stagnation state and one flow direction for the
whole boundary, so a uniform ember inlet goes to SU2 as a Giles boundary (see
``_config``). An inlet that varies along the span goes instead as an ordinary
``MARKER_INLET`` with ``SPECIFIED_INLET_PROFILE``: one row per boundary node,
with the direction worked out at each node. SU2's turbomachinery averaging
picks its inflow marker by name, not by boundary kind, so this marker still
serves as the first zone's turbo inflow.

ember's angles ``Alpha`` and ``Beta`` are in the polar frame ``(x, r,
theta)``; in Cartesian components the same angles point in a different
direction at every theta. The direction is turned to Cartesian at each node
and then into SU2's axes with :func:`~ember.plugins.su2._mesh.to_su2`.

ember imposes only the pitchwise mean at each span station, and the patch holds
one value per span station, so every node at a station gets the same angles and
stagnation state.

In a multizone run SU2 adds the zone number to ``INLET_FILENAME``: the cfg
names ``inlet.dat`` and SU2 reads ``inlet_0.dat``.

Row format (SU2's own template, tab separated)::

    X  Y  Z  TOTAL_TEMPERATURE  TOTAL_PRESSURE  NORMAL-X  NORMAL-Y  NORMAL-Z  [NU_TILDE]

The nodes are matched to the boundary's by coordinates, to an absolute 1e-6, so
the coordinates are written at full precision from the same values the mesh has.
"""

import numpy as np

from ember.plugins.su2._mesh import marker_faces, to_su2, zone_blocks
from ember.plugins.su2._periodic import su2_xyz

INLET_NAME = "inlet.dat"

# SU2's default NU_FACTOR_FREESTREAM: nu_tilde = factor * nu at the inlet.
_NU_FACTOR = 3.0

_QUANTITIES = ("Po", "To", "Alpha", "Beta")


def _varies(a, rtol=1e-6):
    a = np.asarray(a, dtype=float)
    return np.ptp(a) > rtol * max(abs(float(np.mean(a))), 1.0)


def inlet_is_profiled(grid):
    """True if any of the inlet's Po, To, Alpha or Beta varies along the span."""
    inlet = grid.patches.inlet[0]
    return any(_varies(getattr(inlet, q)) for q in _QUANTITIES)


def inlet_zone(grid):
    """The zone holding the inlet: the first, as ``turbo_markers`` assumes."""
    return 0


def inlet_path(workdir, grid):
    """Where SU2 looks for the profile: the zone number added to the stem."""
    stem, ext = INLET_NAME.rsplit(".", 1)
    return workdir / f"{stem}_{inlet_zone(grid)}.{ext}"


def inlet_rows(grid, viscous):
    """The inlet profile as a ``(n_node, n_col)`` array and its column names."""
    iz = inlet_zone(grid)
    block = zone_blocks(grid)[iz]
    patch = grid.patches.inlet[0]
    face = marker_faces(block, iz)["inlet"]
    axis = "ijk".index(face[0])
    at = 0 if face[1] == "0" else -1

    def on_face(a):
        full = np.broadcast_to(np.asarray(a, dtype=float), block.shape)
        return np.take(full, at, axis=axis).ravel()

    def on_patch(a):
        full = np.broadcast_to(np.asarray(a, dtype=float), patch.shape)
        return np.take(full, 0, axis=axis).ravel()

    # The coordinates SU2 was given: SU2 matches the rows to the boundary's
    # nodes by them.
    xyz = su2_xyz(block, iz).reshape(*block.shape, 3)
    x, y, z = (on_face(xyz[..., c]) for c in range(3))
    To, Po = on_patch(patch.To), on_patch(patch.Po)
    alpha = np.radians(on_patch(patch.Alpha))
    beta = np.radians(on_patch(patch.Beta))

    # Unit flow direction in the polar frame, as set_V_Alpha_Beta defines it,
    # then Cartesian at each node, then SU2's axes.
    Vxrt = np.column_stack(
        [np.cos(beta) * np.cos(alpha), np.sin(beta) * np.cos(alpha), np.sin(alpha)]
    )
    n = _polar_to_cart(np.column_stack([x, y, z]), Vxrt)
    X, Y, Z = to_su2(x, y, z)
    NX, NY, NZ = to_su2(n[:, 0], n[:, 1], n[:, 2])

    names = ["COORD-X", "COORD-Y", "COORD-Z", "TOTAL_TEMPERATURE", "TOTAL_PRESSURE",
             "NORMAL-X", "NORMAL-Y", "NORMAL-Z"]  # fmt: skip
    cols = [X, Y, Z, To, Po, NX, NY, NZ]
    if viscous:
        mu = float(np.mean(block.mu))
        names.append("NU_TILDE")
        cols.append(_NU_FACTOR * mu / on_face(block.rho))
    return np.column_stack(cols), names


def _polar_to_cart(xyz, Vxrt):
    """Rotate polar ``(x, r, theta)`` components to Cartesian at ``xyz``.

    ember's polar frame has ``theta = atan2(-z, y)``, and
    ``Vr = Vy cos(theta) - Vz sin(theta)``, ``Vt = -Vy sin(theta) - Vz cos(theta)``.
    That 2x2 matrix is symmetric and squares to the identity, so it is its own
    inverse: ``Vy = Vr cos(theta) - Vt sin(theta)``, ``Vz = -Vr sin(theta) - Vt cos(theta)``.
    """
    theta = np.arctan2(-xyz[:, 2], xyz[:, 1])
    c, s = np.cos(theta), np.sin(theta)
    Vx, Vr, Vt = Vxrt[:, 0], Vxrt[:, 1], Vxrt[:, 2]
    return np.column_stack([Vx, c * Vr - s * Vt, -s * Vr - c * Vt])


def write_inlet_profile(grid, workdir, viscous=False):
    """Write the grid's inlet as SU2's profile file in ``workdir``; return its path."""
    rows, names = inlet_rows(grid, viscous)
    header = (
        "NMARK= 1\nMARKER_TAG= inlet\n"
        f"NROW= {len(rows)}\nNCOL= {len(names)}\n"
        + "# " + "\t".join(names) + "\n"
    )
    path = inlet_path(workdir, grid)
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, rows, delimiter="\t", fmt="%.15e")
    return path
