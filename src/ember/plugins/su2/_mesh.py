"""Write an ember grid as an SU2 ``.su2`` mesh.

Each structured block becomes hexahedra; the block faces become marker quads.
Inlet and outlet patches become the markers ``inlet`` and ``outlet``, and a
periodic patch the marker ``periodic_<face>`` (``periodic_k0`` and so on); every
face without a patch is a wall and goes in the marker ``wall``.

Node numbering is C order over ``(i, j, k)`` and is the order of the points in
the file, so SU2's solution file (which carries the point index) maps back onto
the block with no further bookkeeping.

Limits, each raised as an error rather than written wrongly:

* one block only (no block-to-block merging yet);
* no non-matching, mixing or other patches; periodic patches only as a pair on
  the two ``k`` faces.
"""

import numpy as np

from ember.grid import InletPatch, OutletPatch, PeriodicPatch

# SU2 element type codes (VTK numbering).
_QUAD, _HEXA = 9, 12

_MARKER_BY_PATCH = {InletPatch: "inlet", OutletPatch: "outlet"}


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

    ember's ``(i, j, k)`` need not be right-handed in Cartesian space, and SU2
    wants positive volumes, so the sign is taken from the first cell.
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


def marker_faces(block):
    """The block's boundary markers as ``{marker name: face}``, walls last.

    Raises ``ValueError`` for a patch that cannot be written, as
    :func:`write_su2_mesh` does.
    """
    shape = tuple(block.shape)
    faces = {"i0", "i1", "j0", "j1", "k0", "k1"}
    markers = {}
    for patch in block.patches:
        face = _face_of(patch, shape)
        if face not in faces:
            raise ValueError(f"Two patches cover face {face}")
        if isinstance(patch, PeriodicPatch):
            name = f"periodic_{face}"
        elif type(patch) in _MARKER_BY_PATCH:
            name = _MARKER_BY_PATCH[type(patch)]
        else:
            raise ValueError(
                f"{type(patch).__name__} cannot be written to SU2; only inlet, "
                "outlet and periodic patches are supported"
            )
        faces.discard(face)
        markers[name] = face
    periodic = sorted(n for n in markers if n.startswith("periodic_"))
    if periodic not in ([], ["periodic_k0", "periodic_k1"]):
        raise ValueError(
            f"Periodic patches must be a pair on the k faces, got {periodic}"
        )
    if faces:
        markers["wall"] = sorted(faces)
    return markers


def write_su2_mesh(grid, path):
    """Write ``grid`` to ``path`` as an SU2 mesh; return the marker names.

    Raises
    ------
    NotImplementedError
        For a grid of more than one block.
    ValueError
        For a patch that cannot be written: anything but an inlet, an outlet
        or a pair of periodic patches covering whole block faces.
    """
    if len(grid) != 1:
        raise NotImplementedError("write_su2_mesh handles a single block only")
    block = grid[0]
    shape = tuple(block.shape)
    ni, nj, nk = shape
    x, y, z = (np.asarray(a, dtype=float) for a in (block.x, block.y, block.z))

    idx = np.arange(ni * nj * nk).reshape(shape)

    markers = {}
    for name, face in marker_faces(block).items():
        if isinstance(face, list):  # the wall: every face left over
            markers[name] = np.concatenate([_quads(idx, f) for f in face])
        else:
            markers[name] = _quads(idx, face)

    hexes = _hexahedra(idx, x, y, z)
    n_cell = len(hexes)

    with open(path, "w") as f:
        f.write("NDIME= 3\n")
        f.write(f"NELEM= {n_cell}\n")
        np.savetxt(
            f,
            np.column_stack([np.full(n_cell, _HEXA), hexes, np.arange(n_cell)]),
            fmt="%d",
        )
        f.write(f"NPOIN= {ni * nj * nk}\n")
        np.savetxt(
            f,
            np.column_stack([x.ravel(), y.ravel(), z.ravel(), np.arange(idx.size)]),
            fmt="%.9e %.9e %.9e %d",
        )
        f.write(f"NMARK= {len(markers)}\n")
        for tag, q in markers.items():
            f.write(f"MARKER_TAG= {tag}\n")
            f.write(f"MARKER_ELEMS= {len(q)}\n")
            np.savetxt(f, np.column_stack([np.full(len(q), _QUAD), q]), fmt="%d")
    return list(markers)
