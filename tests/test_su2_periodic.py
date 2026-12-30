import numpy as np
import pytest

import ember.block
import ember.grid
import ember.patch
from conftest import duct
from ember.plugins.su2._periodic import _vertex_areas, periodic_wall_fix
from ember.plugins.su2._zone import grid_zones

NB = 40


def passage(pitch_axis="j", Nb=NB):
    """A one-block grid: x along i, theta along ``pitch_axis``, span along the
    other. The hub and casing radii vary along x, the passage is sheared in
    theta along x and leans along the span, so nothing lines up with an axis.
    """
    ni, n_pitch, n_span = 30, 11, 9
    L = 0.2
    X, S, H = np.meshgrid(
        np.linspace(0, L, ni), np.linspace(0, 1, n_pitch), np.linspace(0, 1, n_span),
        indexing="ij",
    )  # fmt: skip
    rh = 0.4 + 0.05 * np.sin(np.pi * X / L)
    rc = rh + 0.1 + 0.03 * X / L
    R = rh + H * (rc - rh)
    T = 0.6 * X / L + (2 * np.pi / Nb) * S + 0.3 * H * X / L
    xrt = np.stack([X, R, T], axis=-1)
    if pitch_axis == "k":
        xrt = xrt.transpose(0, 2, 1, 3)
    b = ember.block.Block(shape=xrt.shape[:3])
    b.set_xrt(xrt.astype(np.float32))
    b.set_Nb(Nb)
    b.patches.append(ember.patch.InletPatch(i=0))
    b.patches.append(ember.patch.OutletPatch(i=-1))
    b.patches.append(ember.patch.PeriodicPatch(**{pitch_axis: 0}))
    b.patches.append(ember.patch.PeriodicPatch(**{pitch_axis: -1}))
    return ember.grid.Grid([b])


def _zone(grid):
    [zone] = grid_zones(grid)
    return zone


def _moments(zone, xyz):
    """The two copies' moments of wall area about the axis, at each edge pair."""
    quads = zone.markers["wall_0"]
    A = _vertex_areas(xyz, quads, zone.n_point)
    on_wall = np.zeros(zone.n_point, bool)
    on_wall[quads.ravel()] = True
    lo, hi = zone.periodic_points.T
    edge = on_wall[lo] & on_wall[hi]

    def m(P):
        return xyz[P, 1] * A[P, 2] - xyz[P, 2] * A[P, 1]

    return m(lo[edge]), m(hi[edge])


@pytest.mark.parametrize("pitch_axis", ["j", "k"])
def test_general_passage_moments_agree_after_the_fix(pitch_axis):
    zone = _zone(passage(pitch_axis))
    own = zone.xyz
    m0, m1 = _moments(zone, own)
    scale = np.abs(m0).max()
    assert np.abs(m0 - m1).max() > 0.1 * scale

    xyz, info = periodic_wall_fix(zone)
    m0, m1 = _moments(zone, xyz)
    assert np.abs(m0 - m1).max() < 1e-9 * scale
    assert info["mismatch_after"] < 1e-10 < info["mismatch_before"]
    # Small moves, of only the wall nodes beside the periodic faces.
    assert info["max_move"] < 1e-3
    moved = np.linalg.norm(xyz - own, axis=1) > 0
    assert moved.sum() == 4 * zone.blocks[0].shape[0]


def test_same_moves_whichever_axis_carries_the_pitch():
    xj, _ = periodic_wall_fix(_zone(passage("j")))
    xk, _ = periodic_wall_fix(_zone(passage("k")))
    shape = passage("j")[0].shape
    xk = xk.reshape(shape[0], shape[2], shape[1], 3).transpose(0, 2, 1, 3).reshape(-1, 3)
    assert np.allclose(xj, xk, rtol=0, atol=1e-12)


def test_cylindrical_hub_gets_the_tangent_line():
    """For a duct, the first wall node off the periodic edge lands on the line
    tangent to the wall at the edge, a radial shift of about r dtheta^2 / 2."""
    grid = duct()
    b = grid[0]
    xyz, _ = periodic_wall_fix(_zone(grid))
    xyz = xyz.reshape(*b.shape, 3)
    own = np.stack([np.asarray(a, dtype=float) for a in (b.x, b.y, b.z)], axis=-1)
    for j in (0, -1):
        for k_edge, k_nb in ((0, 1), (-1, -2)):
            P, Q = own[:, j, k_edge], xyz[:, j, k_nb]
            radial = P[:, 1:] / np.linalg.norm(P[:, 1:], axis=1)[:, None]
            off_plane = np.einsum("ij,ij->i", Q[:, 1:] - P[:, 1:], radial)
            assert np.abs(off_plane).max() < 1e-9
            r, t = np.asarray(b.r, dtype=float), np.asarray(b.t, dtype=float)
            dt = t[:, j, k_nb] - t[:, j, k_edge]
            shift = np.hypot(Q[:, 1], Q[:, 2]) - r[:, j, k_nb]
            assert np.allclose(shift, r[:, j, k_edge] * dt**2 / 2, rtol=0.05)


def test_moments_agree_on_a_stepped_boundary_over_several_blocks(four_block):
    zone = _zone(four_block)
    m0, m1 = _moments(zone, zone.xyz)
    scale = np.abs(m0).max()
    assert np.abs(m0 - m1).max() > 1e-3 * scale
    xyz, info = periodic_wall_fix(zone)
    m0, m1 = _moments(zone, xyz)
    assert np.abs(m0 - m1).max() < 1e-9 * scale
    # Of the size of the moves on the same duct with a straight boundary.
    _, straight = periodic_wall_fix(_zone(duct()))
    assert info["max_move"] < 1.5 * straight["max_move"]
