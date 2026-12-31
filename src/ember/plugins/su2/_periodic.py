"""Agree SU2's wall normals across a zone's periodic boundary.

SU2 stores the flow at nodes and gives each wall node the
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

:func:`periodic_wall_fix` makes them equal in the mesh SU2 is given. Each wall
node joined to an edge node by a wall-face edge leaving the periodic boundary
is moved along the wall normal there, by Newton steps on the mismatch of every
pair at once. There are more nodes to move than pairs to agree, so the steps
are the smallest that do it. Nothing here assumes which block a node is on,
that the wall is a surface of revolution, or that the boundary is smooth: where
it is stepped, a wall node can be next to two edge nodes, and an edge node can
have none or several beside it. For a cylindrical hub it reduces to putting the
first wall node off the periodic edge on the tangent line through the edge.

The moves are second order in the pitchwise cell angle, ``r dtheta^2 / 2``,
far below a cell. They exist only in the coordinates written for SU2; the
ember grid is not changed, and results map back by point number.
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


def periodic_wall_fix(zone, rtol=1e-12, max_iter=50):
    """The zone's coordinates with the periodic edge mismatch removed.

    Returns ``(xyz, info)``: an ``(n_point, 3)`` array in ember's axes, and a
    dict with the largest moment mismatch before and after, relative to
    ``r |A|`` (for a cylindrical hub, twice the sine of the tilt), the largest
    move, and the iterations taken.
    """
    iz, n, angle = zone.iz, zone.n_point, zone.pitch
    xyz = zone.xyz.copy()
    info = {"mismatch_before": 0.0, "mismatch_after": 0.0, "max_move": 0.0, "iterations": 0}

    P0, P1 = zone.periodic_points.T
    gap = np.column_stack(_rotate(*xyz[P0].T, angle)) - xyz[P1]
    # Relative to the radius, as the rounding of the grid's float32 is.
    if np.abs(gap).max() > 1e-6 * np.abs(xyz).max():
        raise ValueError(
            f"The periodic faces of zone {iz} do not match node for node after a "
            "turn of one pitch"
        )
    on0, on1 = np.zeros(n, bool), np.zeros(n, bool)
    on0[P0], on1[P1] = True, True

    if not zone.wall_markers:
        return xyz, info
    quads = np.concatenate([zone.markers[m] for m in zone.wall_markers])
    on_wall = np.zeros(n, bool)
    on_wall[quads.ravel()] = True
    edge = on_wall[P0] & on_wall[P1]
    P0, P1 = P0[edge], P1[edge]
    if len(P0) == 0:
        return xyz, info
    # Only the wall faces touching an edge node enter its area vector.
    on_edge = np.zeros(n, bool)
    on_edge[P0] = on_edge[P1] = True
    quads = quads[on_edge[quads].any(axis=1)]

    links = np.concatenate([_edge_links(quads, on0), _edge_links(quads, on1)])
    P, Q = links.T
    # A link from one side to the other would mean a pitch of one cell.
    if (on0[Q] | on1[Q]).any():
        raise ValueError(
            f"Zone {iz} is too coarse across the pitch to adjust the wall nodes "
            "next to its periodic faces"
        )

    # Work on the few points of those faces, renumbered from zero.
    pts, local = np.unique(quads, return_inverse=True)
    quads = local.reshape(quads.shape)
    P0, P1, P, Q = (np.searchsorted(pts, a) for a in (P0, P1, P, Q))
    m = len(pts)
    x0 = xyz[pts]

    # Move along the two-sided wall normal at the edge node, fixed up front;
    # a node beside two edge nodes takes their mean.
    A = _vertex_areas(x0, quads, m)
    N0 = A[P0] + np.column_stack(_rotate(*A[P1].T, -angle))
    N = np.zeros((m, 3))
    N[P0], N[P1] = N0, np.column_stack(_rotate(*N0.T, angle))
    nhat = np.zeros((m, 3))
    np.add.at(nhat, Q, N[P] / np.linalg.norm(N[P], axis=1)[:, None])
    Q = np.unique(Q)
    nhat = nhat[Q] / np.linalg.norm(nhat[Q], axis=1)[:, None]

    scale = np.linalg.norm(x0[P0, 1:], axis=1) * np.linalg.norm(N0, axis=1)

    def moved(step):
        x = x0.copy()
        x[Q] += step[:, None] * nhat
        return x

    def mismatch(step):
        x = moved(step)
        A = _vertex_areas(x, quads, m)
        return (_moment(x, A, P0) - _moment(x, A, P1)) / scale

    step = np.zeros(len(Q))
    d = mismatch(step)
    info["mismatch_before"] = float(np.abs(d).max())
    if info["mismatch_before"] >= rtol:
        # The derivative at the start serves throughout: the moves are small.
        h = 1e-6 * float(np.median(np.linalg.norm(x0[quads[:, 1]] - x0[quads[:, 0]], axis=1)))
        J = np.empty((len(P0), len(Q)))
        for q in range(len(Q)):
            probe = np.zeros(len(Q))
            probe[q] = h
            J[:, q] = (mismatch(probe) - d) / h
        inverse = np.linalg.pinv(J, rcond=1e-6)
        for it in range(1, max_iter + 1):
            trial = step - inverse @ d
            d_trial = mismatch(trial)
            # Stop where round-off does.
            if np.abs(d_trial).max() >= np.abs(d).max():
                break
            step, d = trial, d_trial
            info["iterations"] = it
            if np.abs(d).max() < rtol:
                break
    info["mismatch_after"] = float(np.abs(d).max())
    info["max_move"] = float(np.abs(step).max())
    xyz[pts] = moved(step)
    if info["mismatch_after"] > 1e-8:
        logger.warning(
            "Zone %d: the wall normals at the periodic edge still differ by %.3g "
            "after %d iterations; a rotating zone's energy residual may level off",
            iz, info["mismatch_after"], info["iterations"],
        )
    return xyz, info
