"""The periodic pair of a zone, and the wall nodes next to it.

**The pair.** Each zone has two periodic patches, on opposite faces of its
block along any one index direction. One is the other turned about the
machine axis by one pitch, ``2 pi / Nb``; the sign of the turn is read from
the coordinates. :func:`periodic_pair` returns the two faces and that angle.

**The wall nodes.** SU2 stores the flow at nodes and gives each wall node the
area vector of its median dual on the wall: summed, over the wall faces
touching the node, of the quadrilateral (node, edge midpoint, face centroid,
edge midpoint). A node on a periodic face has a partner on the other face, and
the two are one node of the flow, but SU2 builds each one's wall normal from
the faces on its own side only, and applies the wall condition after it has
combined the pair's residuals. Where the wall curves across the periodic
boundary, as a hub or casing does, the two one-sided normals tilt opposite
ways about the axis. A moving wall then does pressure work ``p Vg.n`` that
does not cancel between the two copies, and the reset of the wall-normal
relative velocity drives them to different states. The energy residual of a
rotating zone levels off at a value set by the tilt.

What has to agree is set by the order SU2 works in. Each copy ends an
iteration with the pair's combined residual plus its own wall terms. For
momentum, each copy then removes the component along its own normal, which a
combined residual of zero satisfies whatever the normals. For energy, each
copy adds ``p Vg.A`` with its own area vector ``A``, and both can reach zero only
if ``Vg.A`` is the same at the two. With ``Vg = Omega e_x x r`` that is the
moment of the area vector about the machine axis, ``m = e_x.(r x A)``, which
must be equal at a node and its partner, whatever ``Omega``.

:func:`su2_xyz` makes them equal in the mesh SU2 is given. Each wall node
joined to an edge node ``P`` by a wall-face edge leaving the periodic face is
moved along the wall normal at ``P``, by a Newton step on the mismatch with
the derivative measured, until the moments of ``P`` and its partner agree.
Nothing here assumes which index runs in which direction or that the wall is
a surface of revolution; for a cylindrical hub it reduces to putting the
first wall node off the periodic edge on the tangent line through the edge.

The moves are second order in the pitchwise cell angle, ``r dtheta^2 / 2``,
far below a cell. They exist only in the coordinates written for SU2; the
ember grid is not changed, and results map back by node index.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

def _rotate(x, y, z, phi):
    """Turn points or vector components by ``phi`` about ember's x axis.

    Positive ``phi`` raises ember's ``theta = atan2(-z, y)``.
    """
    c, s = np.cos(phi), np.sin(phi)
    return x, c * y + s * z, c * z - s * y


def _face_nodes(idx, face):
    """Node indices of a whole block face, as a 2D array."""
    axis = "ijk".index(face[0])
    return np.take(idx, 0 if face[1] == "0" else -1, axis=axis)


def periodic_pair(block, iz):
    """The zone's periodic pair as ``(name0, face0, name1, face1, angle)``.

    ``face1`` is ``face0`` turned by ``angle`` radians about the machine axis,
    positive raising ember's theta.

    Raises
    ------
    ValueError
        If the zone does not have exactly two periodic patches on opposite
        faces one pitch apart.
    """
    from ember.plugins.su2._mesh import marker_faces

    markers = marker_faces(block, iz)
    names = sorted(n for n in markers if n.startswith("periodic_"))
    faces = [markers[n] for n in names]
    if len(names) != 2 or faces[0][0] != faces[1][0] or faces[0] == faces[1]:
        raise ValueError(
            f"Zone {iz} needs one periodic pair on opposite faces of its block, "
            f"got {names}; SU2 finds the spanwise sections from the periodic "
            "markers"
        )
    shape = tuple(block.shape)
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    t = np.asarray(block.t, dtype=float).ravel()
    n0, n1 = _face_nodes(idx, faces[0]).ravel(), _face_nodes(idx, faces[1]).ravel()
    dt = np.median(np.angle(np.exp(1j * (t[n1] - t[n0]))))
    pitch = 2.0 * np.pi / float(np.mean(block.Nb))
    if abs(abs(dt) - pitch) > 1e-3 * pitch:
        raise ValueError(
            f"The periodic faces of zone {iz} are {np.degrees(dt):.6g} deg apart, "
            f"not one pitch of {np.degrees(pitch):.6g} deg"
        )
    return names[0], faces[0], names[1], faces[1], float(np.copysign(pitch, dt))


def _wall_quads(idx, wall_faces):
    from ember.plugins.su2._mesh import _quads

    if not wall_faces:
        return np.zeros((0, 4), dtype=int)
    return np.concatenate([_quads(idx, f) for f in wall_faces])


def _vertex_areas(xyz, quads, n):
    """SU2's wall area vector at every node: each face's median-dual quarters."""
    A = np.zeros((n, 3))
    c = xyz[quads].mean(axis=1)
    for p in range(4):
        a = quads[:, p]
        prev, nxt = quads[:, (p - 1) % 4], quads[:, (p + 1) % 4]
        m_prev = 0.5 * (xyz[a] + xyz[prev])
        m_next = 0.5 * (xyz[a] + xyz[nxt])
        # Area vector of the quadrilateral (a, m_next, c, m_prev).
        np.add.at(A, a, 0.5 * np.cross(c - xyz[a], m_prev - m_next))
    return A


def _edge_links(quads, on_face):
    """``(P, Q)`` for each wall-face edge from a node on a face to one off it."""
    links = set()
    for p in range(4):
        a, b = quads[:, p], quads[:, (p + 1) % 4]
        for u, v in ((a, b), (b, a)):
            m = on_face[u] & ~on_face[v]
            links.update(zip(u[m].tolist(), v[m].tolist()))
    return np.array(sorted(links), dtype=int).reshape(-1, 2)


def _moment(xyz, A, P):
    """Moment of the area vector about the machine axis, ``e_x.(r x A)``."""
    r, a = xyz[P], A[P]
    return r[:, 1] * a[:, 2] - r[:, 2] * a[:, 1]


def periodic_wall_fix(block, iz=0, rtol=1e-12, max_iter=50):
    """The block's coordinates with the periodic edge mismatch removed.

    Returns ``(xyz, info)``: an ``(n, 3)`` array in ember's axes, flattened in
    C order, and a dict with the largest moment mismatch before and after,
    relative to ``r |A|`` (for a cylindrical hub, twice the sine of the tilt),
    the largest move, and the iterations taken.
    """
    from ember.plugins.su2._mesh import marker_faces

    shape = tuple(block.shape)
    n = int(np.prod(shape))
    idx = np.arange(n).reshape(shape)
    xyz = np.column_stack(
        [np.asarray(a, dtype=float).ravel() for a in (block.x, block.y, block.z)]
    )
    _, face0, _, face1, angle = periodic_pair(block, iz)
    walls = marker_faces(block, iz).get(f"wall_{iz}", [])
    quads = _wall_quads(idx, walls)
    info = {"mismatch_before": 0.0, "mismatch_after": 0.0, "max_move": 0.0, "iterations": 0}
    if len(quads) == 0:
        return xyz, info

    on_wall = np.zeros(n, bool)
    on_wall[quads.ravel()] = True
    f0, f1 = _face_nodes(idx, face0), _face_nodes(idx, face1)
    # Opposite faces of one block pair node for node in their own 2D order.
    edge = on_wall[f0.ravel()] & on_wall[f1.ravel()]
    P0, P1 = f0.ravel()[edge], f1.ravel()[edge]
    if len(P0) == 0:
        return xyz, info
    gap = np.column_stack(_rotate(*xyz[P0].T, angle)) - xyz[P1]
    if np.abs(gap).max() > 1e-6 * np.ptp(xyz, axis=0).max():
        raise ValueError(
            f"The periodic faces of zone {iz} do not match node for node after a "
            "turn of one pitch"
        )

    on0, on1 = np.zeros(n, bool), np.zeros(n, bool)
    on0[f0.ravel()], on1[f1.ravel()] = True, True
    links = np.concatenate([_edge_links(quads, on0), _edge_links(quads, on1)])
    Q, PQ = links[:, 1], links[:, 0]
    # A node moved from both faces would mean a pitch of one cell.
    if len(np.unique(Q)) != len(Q) or (on0[Q] | on1[Q]).any():
        raise ValueError(
            f"Zone {iz} is too coarse across the pitch to adjust the wall nodes "
            "next to its periodic faces"
        )

    # Which pair each moved node serves.
    pair_of = np.full(n, -1)
    pair_of[P0] = np.arange(len(P0))
    pair_of[P1] = np.arange(len(P1))
    k = pair_of[PQ]

    # Move along the two-sided wall normal at each edge node, fixed up front.
    A = _vertex_areas(xyz, quads, n)
    N0 = A[P0] + np.column_stack(_rotate(*A[P1].T, -angle))
    N1 = np.column_stack(_rotate(*N0.T, angle))
    N = np.zeros((n, 3))
    N[P0], N[P1] = N0, N1
    nhat = N[PQ] / np.linalg.norm(N[PQ], axis=1)[:, None]

    scale = np.linalg.norm(xyz[P0, 1:], axis=1) * np.linalg.norm(N0, axis=1)
    h = 1e-6 * float(np.median(np.linalg.norm(xyz[Q] - xyz[PQ], axis=1)))
    x0 = xyz.copy()

    def mismatch(x):
        A = _vertex_areas(x, quads, n)
        return _moment(x, A, P0) - _moment(x, A, P1)

    for it in range(max_iter + 1):
        d = mismatch(xyz)
        rel = float(np.abs(d / scale).max())
        if it == 0:
            info["mismatch_before"] = rel
        info["mismatch_after"], info["iterations"] = rel, it
        if rel < rtol or it == max_iter:
            break
        # Both sides' nodes move the same way along their own normal, which
        # turns the two one-sided normals opposite ways about the axis; the
        # derivative of the mismatch is measured with that pattern, all pairs
        # at once.
        xp = xyz.copy()
        xp[Q] += h * nhat
        dd = (mismatch(xp) - d) / h
        if (dd == 0.0).any():
            raise ValueError(f"Cannot adjust the wall nodes at zone {iz}'s periodic edge")
        step = -d / dd
        xyz[Q] += step[k][:, None] * nhat
    info["max_move"] = float(np.linalg.norm(xyz - x0, axis=1).max())
    if info["mismatch_after"] > 1e-8:
        logger.warning(
            "Zone %d: the wall normals at the periodic edge still differ by %.3g "
            "after %d iterations; a rotating zone's energy residual may level off",
            iz, info["mismatch_after"], info["iterations"],
        )
    return xyz, info


def su2_xyz(block, iz=0):
    """The coordinates SU2 is given for ``block``, in ember's axes, flattened."""
    return periodic_wall_fix(block, iz)[0]
