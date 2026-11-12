"""Write the SU2 inlet profile file from the grid's inlet patch.

An SU2 ``MARKER_INLET`` takes one flow direction for the whole boundary. ember's
inlet is a spanwise profile of stagnation pressure and temperature and of the
yaw and pitch angles ``Alpha`` and ``Beta``, which are in the polar frame
``(x, r, theta)``; in Cartesian components the same angles point in a different
direction at every theta. So the inlet is always given to SU2 as a profile file
(``SPECIFIED_INLET_PROFILE``), one row per boundary node, with the direction
worked out at each node.

ember imposes only the pitchwise mean at each span station, and the patch holds
one value per span station, so every node at a station gets the same angles and
stagnation state; only the Cartesian direction differs across the pitch.

Row format (SU2's own template, tab separated)::

    x  y  z  TOTAL_TEMPERATURE  TOTAL_PRESSURE  NORMAL-X  NORMAL-Y  NORMAL-Z  [NU_TILDE]

The nodes are matched to the boundary's by coordinates, to an absolute 1e-6, so
the coordinates are written at full precision from the same values the mesh has.
"""

import numpy as np

from ember.plugins.su2._mesh import marker_faces

INLET_NAME = "inlet.dat"

# SU2's default NU_FACTOR_FREESTREAM: nu_tilde = factor * nu at the inlet.
_NU_FACTOR = 3.0


def _face_values(a, patch, axis, at):
    """A patch quantity broadcast to the patch and flattened over its face."""
    full = np.broadcast_to(np.asarray(a, dtype=float), patch.shape)
    return np.take(full, 0, axis=axis).ravel()


def inlet_rows(grid, viscous):
    """The inlet profile as a ``(n_node, n_col)`` array and its column names."""
    block = grid[0]
    patch = grid.patches.inlet[0]
    face = marker_faces(block)["inlet"]
    axis = "ijk".index(face[0])
    at = 0 if face[1] == "0" else -1

    def on_face(a):
        return np.take(np.asarray(a, dtype=float), at, axis=axis).ravel()

    x, y, z = on_face(block.x), on_face(block.y), on_face(block.z)
    To = _face_values(patch.To, patch, axis, at)
    Po = _face_values(patch.Po, patch, axis, at)
    alpha = np.radians(_face_values(patch.Alpha, patch, axis, at))
    beta = np.radians(_face_values(patch.Beta, patch, axis, at))

    # Unit flow direction in the polar frame, as set_V_Alpha_Beta defines it.
    Vxrt = np.column_stack(
        [np.cos(beta) * np.cos(alpha), np.sin(beta) * np.cos(alpha), np.sin(alpha)]
    )
    # Into Cartesian at each node. The polar rotation is its own inverse, so the
    # same transform that ember applies to read Cartesian data in turns it back.
    xyz = np.column_stack([x, y, z])
    n = _polar_to_cart(xyz, Vxrt)

    names = ["COORD-X", "COORD-Y", "COORD-Z", "TOTAL_TEMPERATURE", "TOTAL_PRESSURE",
             "NORMAL-X", "NORMAL-Y", "NORMAL-Z"]  # fmt: skip
    cols = [x, y, z, To, Po, n[:, 0], n[:, 1], n[:, 2]]
    if viscous:
        mu = float(np.mean(block.mu))
        rho = on_face(block.rho)
        names.append("NU_TILDE")
        cols.append(_NU_FACTOR * mu / rho)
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


def write_inlet_profile(grid, path, viscous=False):
    """Write the grid's inlet as an SU2 inlet profile file at ``path``."""
    if len(grid) != 1:
        raise NotImplementedError("one block only")
    rows, names = inlet_rows(grid, viscous)
    header = (
        "NMARK= 1\nMARKER_TAG= inlet\n"
        f"NROW= {len(rows)}\nNCOL= {len(names)}\n"
        + "# " + "\t".join(names) + "\n"
    )
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, rows, delimiter="\t", fmt="%.15e")
