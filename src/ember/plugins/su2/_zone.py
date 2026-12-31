"""Merge the blocks of each blade row into one unstructured SU2 zone.

SU2 takes one unstructured mesh per zone, so the blocks of a row of
:attr:`ember.grid.Grid.rows` are joined into one: nodes on two block faces that
coincide become one point of the zone. Which faces coincide is read from
ember's pairing of the grid's periodic patches, never from the coordinates
alone. ember uses :class:`~ember.patch.PeriodicPatch` for two things, told
apart here by the angle between the two patches of a pair:

* no angle: the blocks touch, and their nodes are merged;
* one pitch, ``2 pi / Nb``: the passage's periodic boundary, whose two sides
  stay separate points and become the zone's periodic markers.

The periodic boundary may then be made of many patches on many blocks, cover
parts of faces, and be stepped. The side at lower theta is always the first
marker, ``periodic_lo_<z>``, and the other, ``periodic_hi_<z>``, is it turned
by plus one pitch.

The boundary markers of zone ``z`` are ``inlet``, ``outlet``, ``mix_in_<z>``
and ``mix_out_<z>`` from the patches of those types, the periodic pair, and the
walls, every part of a block face with no other patch on it. ``wall_<z>`` turns
with the zone. ``shroud_<z>`` is the part of a turning zone's walls that stands
still, such as the casing over a rotor's tips, marked in ember by a
:class:`~ember.patch.RotatingPatch` of zero angular velocity.

Points are numbered in order of first appearance, running over the blocks of
the row and each block's ``(i, j, k)`` in C order. A row of one block with no
joins is therefore numbered as the block is.
"""

from functools import cached_property

import numpy as np

from ember.grid import InletPatch, MixingPatch, OutletPatch, PeriodicPatch
from ember.patch import RotatingPatch

# Two patches are one pitch apart, or touch, to this fraction of a pitch.
_RTOL_PITCH = 1e-3


def _quads(idx, face):
    """Boundary quads of one block face, shape ``(n, m, 4)`` over its cells."""
    q = {
        "i0": (idx[0, :-1, :-1], idx[0, 1:, :-1], idx[0, 1:, 1:], idx[0, :-1, 1:]),
        "i1": (idx[-1, :-1, :-1], idx[-1, :-1, 1:], idx[-1, 1:, 1:], idx[-1, 1:, :-1]),
        "j0": (idx[:-1, 0, :-1], idx[:-1, 0, 1:], idx[1:, 0, 1:], idx[1:, 0, :-1]),
        "j1": (idx[:-1, -1, :-1], idx[1:, -1, :-1], idx[1:, -1, 1:], idx[:-1, -1, 1:]),
        "k0": (idx[:-1, :-1, 0], idx[1:, :-1, 0], idx[1:, 1:, 0], idx[:-1, 1:, 0]),
        "k1": (idx[:-1, :-1, -1], idx[:-1, 1:, -1], idx[1:, 1:, -1], idx[1:, :-1, -1]),
    }[face]
    return np.stack(q, axis=-1)


def _hexahedra(idx, xyz):
    """Hexahedra in VTK order, flipped if ``(i, j, k)`` is left-handed in SU2.

    SU2 wants positive volumes. Its axes are a reflection of ember's (see
    :func:`ember.plugins.su2._mesh.to_su2`), so a block that is right-handed in
    ember's is the one to flip.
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
    p = xyz[hexes[:, 0]]
    triple = np.einsum(
        "ij,ij->i",
        np.cross(xyz[hexes[:, 1]] - p, xyz[hexes[:, 3]] - p),
        xyz[hexes[:, 4]] - p,
    )
    if np.sum(triple) > 0:
        hexes = hexes[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    return hexes


def _face_of(patch, shape):
    """The block face a patch is on, and the slices of the face's cells it covers."""
    lim = np.asarray(patch.ijk_lim_abs)
    axis = int(patch.const_dim)
    at = int(lim[axis, 0])
    if at not in (0, shape[axis] - 1):
        raise ValueError(f"{type(patch).__name__} does not lie on a block face")
    cells = tuple(slice(int(lim[a, 0]), int(lim[a, 1])) for a in range(3) if a != axis)
    return f"{'ijk'[axis]}{0 if at == 0 else 1}", cells


def _merge(n, a, b):
    """Label ``n`` nodes so that ``a[m]`` and ``b[m]`` share one, for every ``m``.

    The label is the lowest index of the nodes joined together.
    """
    label = np.arange(n)
    while len(a):
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    return label


class Zone:
    """The blocks of one row as one unstructured SU2 zone.

    Attributes
    ----------
    iz : int
        Zone number, from zero at the inlet.
    blocks : list of Block
    n_point : int
    point_of : list of ndarray
        The zone point of every node of each block, in the block's shape.
    xyz : ndarray, shape (n_point, 3)
        The grid's own coordinates, in ember's axes.
    hexes : ndarray, shape (n_cell, 8)
    markers : dict
        ``{marker name: (n, 4) array of points}``.
    periodic_points : ndarray, shape (n, 2)
        Each point of ``periodic_lo_<z>`` and its partner on ``periodic_hi_<z>``.
    pitch : float
        Angle from the first side to the second, in radians, always positive.
    """

    def __init__(self, grid, iz, rows, bids):
        self.iz = iz
        self.blocks = [grid[b] for b in bids]
        blocks = self.blocks
        self.Nb = self._common("Nb", "number of blades")
        self.Omega = self._common("Omega", "angular velocity")
        self.pitch = 2.0 * np.pi / self.Nb

        shapes = [tuple(b.shape) for b in blocks]
        start = np.cumsum([0] + [int(np.prod(s)) for s in shapes])
        node = [np.arange(np.prod(s)).reshape(s) + o for s, o in zip(shapes, start)]
        local = {bid: k for k, bid in enumerate(bids)}

        joins, turns = self._pair_nodes(grid, bids, local, node)
        label = _merge(start[-1], *joins)
        _, point = np.unique(label, return_inverse=True)
        self.n_point = int(point.max()) + 1
        self.point_of = [point[n] for n in node]
        self._count = np.bincount(point, minlength=self.n_point)

        self.xyz = np.column_stack(
            [self.gather([getattr(b, c) for b in blocks]) for c in "xyz"]
        )
        self.hexes = np.concatenate([_hexahedra(p, self.xyz) for p in self.point_of])
        self.periodic_points = np.unique(point[turns], axis=0)
        for side in self.periodic_points.T:
            if len(np.unique(side)) != len(side):
                raise ValueError(f"The periodic nodes of zone {iz} do not pair one to one")
        self.markers = self._find_markers(grid, rows, bids, shapes)

    def _common(self, name, what):
        """The one value every block of the row must share."""
        v = [float(np.mean(getattr(b, name))) for b in self.blocks]
        if np.ptp(v) > 1e-6 * abs(v[0]):
            raise ValueError(f"The blocks of row {self.iz} do not share one {what}: {v}")
        return v[0]

    def _pair_nodes(self, grid, bids, local, node):
        """Node pairs to merge, as two arrays, and pairs one pitch apart, as rows.

        Also records which side of the pitch each patch is on.
        """
        a, b, turns = [], [], []
        self._side = {}  # (bid, pid): "lo" or "hi", or None for a join
        for (bid, pid), ((bid1, pid1), transform) in grid.connectivity.periodic.pair().items():
            if bid not in local or (bid, pid) in self._side:
                continue
            p, p1 = grid[bid].patches[pid], grid[bid1].patches[pid1]
            ijk = tuple(p.get_ijk_node().reshape(-1, 3).T)
            ijk1 = tuple(p1.get_ijk_node(*transform).reshape(-1, 3).T)
            n, n1 = node[local[bid]][ijk], node[local[bid1]][ijk1]
            t = np.asarray(grid[bid].t, dtype=float)[ijk]
            t1 = np.asarray(grid[bid1].t, dtype=float)[ijk1]
            # Wrapped to (-pi, pi], in pitches.
            turn = float(np.median(np.angle(np.exp(1j * (t1 - t))))) / self.pitch
            if abs(turn) < _RTOL_PITCH:
                a.append(n)
                b.append(n1)
                sides = (None, None)
            elif abs(turn - 1.0) < _RTOL_PITCH:
                turns.append(np.column_stack([n, n1]))
                sides = ("lo", "hi")
            elif abs(turn + 1.0) < _RTOL_PITCH:
                turns.append(np.column_stack([n1, n]))
                sides = ("hi", "lo")
            else:
                raise ValueError(
                    f"Periodic patches of zone {self.iz} are {turn:.6g} pitches "
                    "apart, neither touching nor one pitch apart"
                )
            self._side[bid, pid], self._side[bid1, pid1] = sides
        if not turns:
            raise ValueError(
                f"Zone {self.iz} has no periodic pair one pitch apart; SU2 finds the "
                "spanwise sections from the periodic markers"
            )
        empty = [np.zeros(0, dtype=int)]
        return (np.concatenate(a or empty), np.concatenate(b or empty)), np.concatenate(turns)

    def _find_markers(self, grid, rows, bids, shapes):
        iz, found, walls, shroud = self.iz, {}, [], []
        row_of = {bid: r for r, row in enumerate(rows) for bid in row}
        mixing = grid.connectivity.mixing.pair()
        for bid, points, shape, block in zip(bids, self.point_of, shapes, self.blocks):
            quads = {f + s: _quads(points, f + s) for f in "ijk" for s in "01"}
            free = {f: np.ones(q.shape[:2], bool) for f, q in quads.items()}
            still = {f: np.zeros(q.shape[:2], bool) for f, q in quads.items()}
            for pid, patch in enumerate(block.patches):
                face, cells = _face_of(patch, shape)
                if isinstance(patch, RotatingPatch):
                    # Says how fast a wall turns, not that there is one.
                    still[face][cells] = self._stands_still(patch)
                    continue
                # Mixing is tested first: it subclasses the inflow and outflow types.
                if isinstance(patch, MixingPatch):
                    facing = row_of[mixing[bid, pid][0][0]]
                    name = f"mix_out_{iz}" if facing > iz else f"mix_in_{iz}"
                elif isinstance(patch, InletPatch):
                    name = "inlet"
                elif isinstance(patch, OutletPatch):
                    name = "outlet"
                elif isinstance(patch, PeriodicPatch):
                    side = self._side[bid, pid]
                    name = None if side is None else f"periodic_{side}_{iz}"
                else:
                    raise ValueError(
                        f"{type(patch).__name__} cannot be written to SU2; only inlet, "
                        "outlet, mixing, periodic and rotating patches are supported"
                    )
                if not free[face][cells].all():
                    raise ValueError(f"Two patches cover part of face {face} of block {bid}")
                free[face][cells] = False
                if name is not None:
                    found.setdefault(name, []).append(quads[face][cells].reshape(-1, 4))
            walls += [quads[f][free[f] & ~still[f]] for f in quads]
            shroud += [quads[f][free[f] & still[f]] for f in quads]
        out = {name: np.concatenate(found[name]) for name in sorted(found)}
        for name, parts in ((f"shroud_{iz}", shroud), (f"wall_{iz}", walls)):
            quads = np.concatenate(parts)
            if len(quads):
                out[name] = quads
        return out

    def _stands_still(self, patch):
        """True for a stationary wall of a turning zone, False if it turns with it."""
        Omega = float(patch.Omega)
        if abs(Omega - self.Omega) <= 1e-6 * abs(self.Omega):
            return False
        if Omega == 0.0:
            return True
        raise ValueError(
            f"A wall of zone {self.iz} turns at {Omega:.6g} rad/s and the zone at "
            f"{self.Omega:.6g}; SU2 takes walls that turn with their zone or stand still"
        )

    @property
    def wall_markers(self):
        """Names of the zone's wall markers."""
        return [m for m in self.markers if m.startswith(("wall_", "shroud_"))]

    def gather(self, values):
        """One field over the zone's points from its values on each block.

        The copies of a node on several blocks are averaged.
        """
        total = np.zeros(self.n_point)
        for point, block, v in zip(self.point_of, self.blocks, values):
            v = np.broadcast_to(np.asarray(v, dtype=float), tuple(block.shape))
            total += np.bincount(point.ravel(), v.ravel(), minlength=self.n_point)
        return total / self._count

    @cached_property
    def su2_xyz(self):
        """The coordinates SU2 is given, in ember's axes.

        The grid's own, but for the wall nodes next to the periodic boundary;
        see :func:`ember.plugins.su2._periodic.periodic_wall_fix`.
        """
        from ember.plugins.su2._periodic import periodic_wall_fix

        return periodic_wall_fix(self)[0]


def grid_zones(grid):
    """The zones of a grid, one per row, inlet first.

    Raises
    ------
    ValueError
        For a patch that cannot be written, a row without a periodic pair one
        pitch apart, blocks of a row that differ in blade count or rotation,
        or more than one inlet or outlet patch.
    """
    for patches, what in ((grid.patches.inlet, "inlet"), (grid.patches.outlet, "outlet")):
        if len(patches) != 1:
            raise ValueError(f"The grid needs one {what} patch, not {len(patches)}")
    index = {id(b): bid for bid, b in enumerate(grid)}
    rows = [[index[id(b)] for b in row] for row in grid.rows]
    return [Zone(grid, iz, rows, bids) for iz, bids in enumerate(rows)]
