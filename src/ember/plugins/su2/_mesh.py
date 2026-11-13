"""Write an ember grid as a multizone SU2 ``.su2`` mesh for a turbomachinery run.

Each row of :attr:`ember.grid.Grid.rows` becomes one SU2 zone, written in
order from inlet to outlet as an ``IZONE=`` section of a single file. A row
must be a single structured block for now. The block's cells become hexahedra
and its faces marker quads:

* the inlet patch is ``inlet`` and the outlet patch ``outlet``;
* a mixing patch on the ``i0`` face is ``mix_in_<z>``, on the ``i1`` face
  ``mix_out_<z>``, for zone ``z``;
* the periodic pair, on two opposite faces along any index direction, is
  ``periodic_<face>_<z>``, for instance ``periodic_k0_<z>`` and
  ``periodic_k1_<z>``;
* every face left over is a wall, ``wall_<z>``.

Every row needs the periodic pair: SU2 finds the spanwise sections of its
turbomachinery boundaries from the nodes they share with the zone's periodic
markers. The wall nodes next to the periodic faces are moved slightly in the
coordinates written, so that SU2's wall normals agree across the pair; see
:mod:`ember.plugins.su2._periodic`.

SU2's turbomachinery code takes the machine axis as ``z``. ember's is ``x``,
with ``theta = atan2(-z, y)``. The mesh is therefore written in SU2
coordinates ``(X, Y, Z) = (y, -z, x)`` (see :func:`to_su2`). SU2's angle
``atan2(Y, X)`` is then ember's ``theta``, so a tangential velocity, a flow
angle and a rotation rate about the axis carry the same sign in both. The map
is a reflection; the hexahedra are flipped to positive volume as usual.

Node numbering within a zone is C order over ``(i, j, k)`` and is the order of
the points in the file, so a zone's solution file maps back onto its block
with no further bookkeeping.
"""

import numpy as np

from ember.grid import InletPatch, MixingPatch, OutletPatch, PeriodicPatch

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


def zone_blocks(grid):
    """The block of each zone, one per row of ``grid.rows``, inlet first.

    Raises
    ------
    NotImplementedError
        For a row of more than one block.
    """
    rows = grid.rows
    for iz, row in enumerate(rows):
        if len(row) != 1:
            raise NotImplementedError(
                f"Row {iz} has {len(row)} blocks; only one block per row can "
                "be written to SU2 yet"
            )
    return [row[0] for row in rows]


def _face_of(patch, shape):
    """Name of the block face a patch covers: ``i0``, ``i1``, ``j0`` ..."""
    lim = np.asarray(patch.ijk_lim_abs)
    axis = int(patch.const_dim)
    at = int(lim[axis, 0])
    if at not in (0, shape[axis] - 1):
        raise ValueError(f"{type(patch).__name__} does not lie on a block face")
    face = f"{'ijk'[axis]}{0 if at == 0 else 1}"
    for a in range(3):
        if a != axis and tuple(lim[a]) != (0, shape[a] - 1):
            raise ValueError(
                f"{type(patch).__name__} covers part of face {face}; only "
                "whole-face patches can be written"
            )
    return face


def marker_faces(block, iz):
    """Zone ``iz``'s boundary markers as ``{marker name: face}``, wall last.

    The wall maps to the list of faces left over.

    Raises
    ------
    ValueError
        For a patch that cannot be written, or a zone without one periodic
        pair on opposite faces.
    """
    shape = tuple(block.shape)
    faces = {"i0", "i1", "j0", "j1", "k0", "k1"}
    markers = {}
    for patch in block.patches:
        face = _face_of(patch, shape)
        if face not in faces:
            raise ValueError(f"Two patches cover face {face} of zone {iz}")
        # Mixing is tested first: it subclasses the inflow and outflow types.
        if isinstance(patch, MixingPatch):
            if face not in ("i0", "i1"):
                raise ValueError(f"A mixing patch must be on an i face, not {face}")
            name = f"mix_in_{iz}" if face == "i0" else f"mix_out_{iz}"
        elif isinstance(patch, InletPatch):
            name = "inlet"
        elif isinstance(patch, OutletPatch):
            name = "outlet"
        elif isinstance(patch, PeriodicPatch):
            name = f"periodic_{face}_{iz}"
        else:
            raise ValueError(
                f"{type(patch).__name__} cannot be written to SU2; only inlet, "
                "outlet, mixing and periodic patches are supported"
            )
        faces.discard(face)
        markers[name] = face
    periodic = sorted(n for n in markers if n.startswith("periodic_"))
    pfaces = [markers[n] for n in periodic]
    if len(periodic) != 2 or pfaces[0][0] != pfaces[1][0]:
        raise ValueError(
            f"Zone {iz} needs one periodic pair on opposite faces of its block, "
            f"got {periodic}; SU2 finds the spanwise sections from the periodic "
            "markers"
        )
    if faces:
        markers[f"wall_{iz}"] = sorted(faces)
    return markers


def turbo_markers(grid):
    """The inflow and outflow marker of each zone, as ``[(inflow, outflow)]``.

    The first zone's inflow is the inlet and the last zone's outflow is the
    outlet; between zones, each pair of facing mixing patches joins them.

    Raises
    ------
    ValueError
        If the zones are not joined in a chain from inlet to outlet.
    """
    blocks = zone_blocks(grid)
    nz = len(blocks)
    out = []
    for iz, block in enumerate(blocks):
        names = marker_faces(block, iz)
        inflow = "inlet" if iz == 0 else f"mix_in_{iz}"
        outflow = "outlet" if iz == nz - 1 else f"mix_out_{iz}"
        for name in (inflow, outflow):
            if name not in names:
                raise ValueError(
                    f"Zone {iz} of {nz} has no marker {name}: the rows must "
                    "run from an inlet through mixing planes to an outlet"
                )
        out.append((inflow, outflow))
    return out


def _quads(idx, face):
    """Boundary quads of one block face as an ``(n, 4)`` array of node indices."""
    q = {
        "i0": (idx[0, :-1, :-1], idx[0, 1:, :-1], idx[0, 1:, 1:], idx[0, :-1, 1:]),
        "i1": (idx[-1, :-1, :-1], idx[-1, :-1, 1:], idx[-1, 1:, 1:], idx[-1, 1:, :-1]),
        "j0": (idx[:-1, 0, :-1], idx[:-1, 0, 1:], idx[1:, 0, 1:], idx[1:, 0, :-1]),
        "j1": (idx[:-1, -1, :-1], idx[1:, -1, :-1], idx[1:, -1, 1:], idx[:-1, -1, 1:]),
        "k0": (idx[:-1, :-1, 0], idx[1:, :-1, 0], idx[1:, 1:, 0], idx[:-1, 1:, 0]),
        "k1": (idx[:-1, :-1, -1], idx[:-1, 1:, -1], idx[1:, 1:, -1], idx[1:, :-1, -1]),
    }[face]
    return np.stack([a.ravel() for a in q], axis=1)


def _hexahedra(idx, x, y, z):
    """Hexahedra in VTK order, flipped if ``(i, j, k)`` is left-handed.

    ember's ``(i, j, k)`` need not be right-handed in the written coordinates,
    and SU2 wants positive volumes, so the sign is taken from the first cell.
    """
    c = [
        idx[:-1, :-1, :-1],
        idx[1:, :-1, :-1],
        idx[1:, 1:, :-1],
        idx[:-1, 1:, :-1],
        idx[:-1, :-1, 1:],
        idx[1:, :-1, 1:],
        idx[1:, 1:, 1:],
        idx[:-1, 1:, 1:],
    ]
    hexes = np.stack([a.ravel() for a in c], axis=1)

    xyz = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    h = hexes[0]
    triple = np.dot(
        np.cross(xyz[h[1]] - xyz[h[0]], xyz[h[3]] - xyz[h[0]]),
        xyz[h[4]] - xyz[h[0]],
    )
    if triple < 0:
        hexes = hexes[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    return hexes


def su2_coords(block, iz=0):
    """The node coordinates SU2 is given for a zone, in SU2's frame, flattened.

    The block's own, but for the wall nodes next to the periodic faces; see
    :func:`ember.plugins.su2._periodic.su2_xyz`.
    """
    from ember.plugins.su2._periodic import su2_xyz

    return to_su2(*su2_xyz(block, iz).T)


def _write_zone(f, block, iz, nz):
    shape = tuple(block.shape)
    n = int(np.prod(shape))
    X, Y, Z = (a.reshape(shape) for a in su2_coords(block, iz))
    idx = np.arange(n).reshape(shape)

    hexes = _hexahedra(idx, X, Y, Z)
    if nz > 1:
        f.write(f"IZONE= {iz + 1}\n")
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
        np.column_stack([X.ravel(), Y.ravel(), Z.ravel(), np.arange(n)]),
        fmt="%.15e %.15e %.15e %d",
    )
    markers = marker_faces(block, iz)
    f.write(f"NMARK= {len(markers)}\n")
    for tag, face in markers.items():
        faces = face if isinstance(face, list) else [face]
        q = np.concatenate([_quads(idx, fc) for fc in faces])
        f.write(f"MARKER_TAG= {tag}\n")
        f.write(f"MARKER_ELEMS= {len(q)}\n")
        np.savetxt(f, np.column_stack([np.full(len(q), _QUAD), q]), fmt="%d")
    return list(markers)


def write_su2_mesh(grid, path):
    """Write ``grid`` to ``path`` as a multizone SU2 mesh.

    Returns the marker names of each zone, as a list of lists.

    Raises
    ------
    NotImplementedError
        For a row of more than one block.
    ValueError
        For a patch that cannot be written, a zone without its periodic pair,
        or rows not joined from inlet to outlet.
    """
    blocks = zone_blocks(grid)
    turbo_markers(grid)  # check the chain before writing anything
    nz = len(blocks)
    with open(path, "w") as f:
        # SU2's reader stops at the first IZONE= of a one-zone mesh, so a
        # single zone is written as a plain mesh.
        if nz > 1:
            f.write(f"NZONE= {nz}\n")
        return [_write_zone(f, block, iz, nz) for iz, block in enumerate(blocks)]
