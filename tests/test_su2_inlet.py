import numpy as np
import pytest

from ember.plugins.su2 import write_inlet_profile
from ember.plugins.su2._inlet import inlet_is_profiled, inlet_rows
from ember.plugins.su2._mesh import from_su2, su2_coords
from ember.plugins.su2._zone import grid_zones


@pytest.fixture(params=["one_row", "two_row", "stepped"])
def grid(request):
    return request.getfixturevalue(request.param)


def _shape(grid):
    _, nj, nk = grid[0].shape
    return nj, nk


def _ember(rows):
    """Coordinates and direction back in ember's axes."""
    xyz = np.column_stack(from_su2(rows[:, 0], rows[:, 1], rows[:, 2]))
    n = np.column_stack(from_su2(rows[:, 5], rows[:, 6], rows[:, 7]))
    return xyz, n


def _angles(rows):
    """Yaw and pitch in degrees recovered from the direction.

    Works in the polar frame, rotating back with ember's own forward transform
    (theta = atan2(-z, y)), so it does not share the writer's inverse.
    """
    xyz, n = _ember(rows)
    theta = np.arctan2(-xyz[:, 2], xyz[:, 1])
    Vr = n[:, 1] * np.cos(theta) - n[:, 2] * np.sin(theta)
    Vt = -n[:, 1] * np.sin(theta) - n[:, 2] * np.cos(theta)
    return np.degrees(np.arcsin(Vt)), np.degrees(np.arctan2(Vr, n[:, 0]))


def test_axial_inlet_points_along_su2_z(grid):
    nj, nk = _shape(grid)
    rows, names = inlet_rows(grid, viscous=False)
    assert rows.shape == (nj * nk, 8)
    assert names[:5] == ["COORD-X", "COORD-Y", "COORD-Z", "TOTAL_TEMPERATURE", "TOTAL_PRESSURE"]
    assert np.allclose(rows[:, 5:8], [0.0, 0.0, 1.0], atol=1e-7)


def test_viscous_adds_nu_tilde(grid):
    rows, names = inlet_rows(grid, viscous=True)
    assert rows.shape[1] == 9 and names[-1] == "NU_TILDE"
    assert (rows[:, -1] > 0).all()


def test_swirl_and_pitch_are_recovered_from_the_directions(grid):
    grid.patches.inlet[0].set_Alpha(20.0)
    grid.patches.inlet[0].set_Beta(5.0)
    rows, _ = inlet_rows(grid, viscous=False)
    yaw, pitch = _angles(rows)
    assert np.allclose(yaw, 20.0, atol=1e-4)
    assert np.allclose(pitch, 5.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(rows[:, 5:8], axis=1), 1.0)


def test_swirl_has_su2s_tangential_sign(grid):
    # SU2's tangential direction is atan2(Y, X) increasing, which is ember's
    # +theta, so positive Alpha is positive SU2 tangential velocity.
    grid.patches.inlet[0].set_Alpha(20.0)
    rows, _ = inlet_rows(grid, viscous=False)
    X, Y = rows[:, 0], rows[:, 1]
    t = np.arctan2(Y, X)
    Vt = -rows[:, 5] * np.sin(t) + rows[:, 6] * np.cos(t)
    assert np.allclose(Vt, np.sin(np.radians(20.0)), atol=1e-6)


def test_spanwise_profile_varies_with_j_and_direction_varies_across_pitch(grid):
    nj, nk = _shape(grid)
    span = np.linspace(0.0, 30.0, nj)
    grid.patches.inlet[0].set_Alpha(span.reshape(1, nj, 1))
    assert inlet_is_profiled(grid)
    rows, _ = inlet_rows(grid, viscous=False)
    yaw, _ = _angles(rows)
    # Rows run over the face in (j, k) order.
    assert np.allclose(yaw.reshape(nj, nk), span[:, None], atol=1e-4)
    # The Cartesian direction at one span station changes across the pitch.
    assert np.ptp(rows[:, 5].reshape(nj, nk)[-1]) > 1e-3


def test_uniform_inlet_is_not_profiled(grid):
    assert not inlet_is_profiled(grid)


def test_stagnation_state_comes_from_the_patch(grid):
    nj, nk = _shape(grid)
    p = grid.patches.inlet[0]
    p.set_Po_To(np.linspace(1e5, 1.1e5, nj).reshape(1, nj, 1), 300.0)
    rows, _ = inlet_rows(grid, viscous=False)
    Po = np.broadcast_to(np.asarray(p.Po, dtype=float), p.shape)[0]
    To = np.broadcast_to(np.asarray(p.To, dtype=float), p.shape)[0]
    assert np.allclose(rows[:, 3].reshape(nj, nk), To, rtol=1e-6)
    assert np.allclose(rows[:, 4].reshape(nj, nk), Po, rtol=1e-6)


def test_rows_are_at_the_inlet_nodes_as_written_to_the_mesh(grid):
    # SU2 matches the rows to the boundary's nodes by coordinates, so they
    # must be the mesh's, including the wall nodes moved beside the periodic
    # faces.
    rows, _ = inlet_rows(grid, viscous=False)
    b = grid[0]
    pts = np.column_stack(su2_coords(grid_zones(grid)[0]))
    # The first block's nodes come first, in its own order.
    mesh = pts[: b.size].reshape(*b.shape, 3)[0].reshape(-1, 3)
    assert np.allclose(rows[:, :3], mesh, rtol=0, atol=1e-12)
    xyz, _ = _ember(rows)
    assert np.allclose(xyz[:, 0], np.asarray(b.x, dtype=float)[0].ravel(), rtol=0, atol=1e-12)


def test_file_is_named_for_the_zone_with_su2s_header(tmp_path, grid):
    nj, nk = _shape(grid)
    path = write_inlet_profile(grid, tmp_path, viscous=True)
    assert path == tmp_path / "inlet_0.dat"
    lines = path.read_text().splitlines()
    assert lines[0] == "NMARK= 1" and lines[1] == "MARKER_TAG= inlet"
    assert lines[2] == f"NROW= {nj * nk}" and lines[3] == "NCOL= 9"
    assert lines[4].startswith("# COORD-X") and len(lines) == 5 + nj * nk
