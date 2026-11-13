import numpy as np
import pytest

import ember.block
import ember.patch
from conftest import duct
from ember.plugins.su2._periodic import (
    _face_nodes,
    _vertex_areas,
    _wall_quads,
    periodic_pair,
    periodic_wall_fix,
)

NB = 40


def passage(pitch_axis="j", Nb=NB):
    """A bare block: x along i, theta along ``pitch_axis``, span along the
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
    return b


def _moments(block, xyz):
    """The two copies' moments of wall area about the axis, at each edge pair."""
    shape = tuple(block.shape)
    n = int(np.prod(shape))
    idx = np.arange(n).reshape(shape)
    _, f0, _, f1, _ = periodic_pair(block, 0)
    walls = [f for f in ("i0", "i1", "j0", "j1", "k0", "k1") if f[0] not in ("i", f0[0])]
    quads = _wall_quads(idx, walls)
    A = _vertex_areas(xyz, quads, n)
    on_wall = np.zeros(n, bool)
    on_wall[quads.ravel()] = True
    a, b = _face_nodes(idx, f0).ravel(), _face_nodes(idx, f1).ravel()
    edge = on_wall[a] & on_wall[b]

    def m(P):
        return xyz[P, 1] * A[P, 2] - xyz[P, 2] * A[P, 1]

    return m(a[edge]), m(b[edge])


@pytest.mark.parametrize("pitch_axis", ["j", "k"])
def test_pair_found_on_any_axis_with_its_turn(pitch_axis):
    b = passage(pitch_axis)
    name0, f0, name1, f1, angle = periodic_pair(b, 0)
    assert (f0, f1) == (f"{pitch_axis}0", f"{pitch_axis}1")
    assert (name0, name1) == (f"periodic_{f0}_0", f"periodic_{f1}_0")
    assert angle == pytest.approx(2 * np.pi / NB, rel=1e-5)


@pytest.mark.parametrize("pitch_axis", ["j", "k"])
def test_general_passage_moments_agree_after_the_fix(pitch_axis):
    b = passage(pitch_axis)
    own = np.column_stack([np.asarray(a, dtype=float).ravel() for a in (b.x, b.y, b.z)])
    m0, m1 = _moments(b, own)
    scale = np.abs(m0).max()
    assert np.abs(m0 - m1).max() > 0.1 * scale

    xyz, info = periodic_wall_fix(b, 0)
    m0, m1 = _moments(b, xyz)
    assert np.abs(m0 - m1).max() < 1e-9 * scale
    assert info["mismatch_after"] < 1e-10 < info["mismatch_before"]
    # Small moves, of only the wall nodes beside the periodic faces.
    assert info["max_move"] < 1e-3
    moved = np.linalg.norm(xyz - own, axis=1) > 0
    assert moved.sum() == 4 * b.shape[0]


def test_same_moves_whichever_axis_carries_the_pitch():
    xj, _ = periodic_wall_fix(passage("j"), 0)
    xk, _ = periodic_wall_fix(passage("k"), 0)
    shape = passage("j").shape
    xk = xk.reshape(shape[0], shape[2], shape[1], 3).transpose(0, 2, 1, 3).reshape(-1, 3)
    assert np.allclose(xj, xk, rtol=0, atol=1e-12)


def test_cylindrical_hub_gets_the_tangent_line():
    """For a duct, the first wall node off the periodic edge lands on the line
    tangent to the wall at the edge, a radial shift of about r dtheta^2 / 2."""
    b = duct()[0]
    xyz, _ = periodic_wall_fix(b, 0)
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


def test_pair_not_one_pitch_apart_is_refused():
    b = passage("j", Nb=NB)
    b.set_Nb(NB + 3)
    with pytest.raises(ValueError, match="not one pitch"):
        periodic_pair(b, 0)
