import numpy as np
import pytest

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver, write_inlet_profile
from ember.plugins.su2._inlet import inlet_rows

NJ, NK = 9, 7


@pytest.fixture(params=["closed", "periodic"])
def grid(request):
    kw = {"periodic_k": "full"} if request.param == "periodic" else {}
    return build_duct_grid(ncell=8000, cluster=False, nj=NJ, nk=NK, **kw)


def _angles(rows):
    """Yaw and pitch in degrees recovered from the Cartesian direction.

    Works in the polar frame, rotating back with ember's own forward transform
    (theta = atan2(-z, y)), so it does not share the writer's inverse.
    """
    x, y, z = rows[:, 0], rows[:, 1], rows[:, 2]
    n = rows[:, 5:8]
    theta = np.arctan2(-z, y)
    Vr = n[:, 1] * np.cos(theta) - n[:, 2] * np.sin(theta)
    Vt = -n[:, 1] * np.sin(theta) - n[:, 2] * np.cos(theta)
    Vx = n[:, 0]
    return np.degrees(np.arcsin(Vt)), np.degrees(np.arctan2(Vr, Vx))


def test_axial_inlet_points_along_x(grid):
    rows, names = inlet_rows(grid, viscous=False)
    assert rows.shape == (NJ * NK, 8)
    assert names[:5] == ["COORD-X", "COORD-Y", "COORD-Z", "TOTAL_TEMPERATURE", "TOTAL_PRESSURE"]
    assert np.allclose(rows[:, 5:8], [1.0, 0.0, 0.0], atol=1e-7)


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


def test_spanwise_profile_varies_with_j_and_direction_varies_across_pitch(grid):
    span = np.linspace(0.0, 30.0, NJ)
    grid.patches.inlet[0].set_Alpha(span.reshape(1, NJ, 1))
    rows, _ = inlet_rows(grid, viscous=False)
    yaw, _ = _angles(rows)
    # Rows run over the face in (j, k) order.
    assert np.allclose(yaw.reshape(NJ, NK), span[:, None], atol=1e-4)
    # The Cartesian direction at one span station changes across the pitch.
    ny = rows[:, 6].reshape(NJ, NK)
    assert np.ptp(ny[-1]) > 1e-3


def test_stagnation_state_comes_from_the_patch(grid):
    rows, _ = inlet_rows(grid, viscous=False)
    p = grid.patches.inlet[0]
    assert np.allclose(rows[:, 3].reshape(NJ, NK), np.asarray(p.To).reshape(NJ, 1), rtol=1e-6)
    assert np.allclose(rows[:, 4].reshape(NJ, NK), np.asarray(p.Po).reshape(NJ, 1), rtol=1e-6)


def test_rows_are_at_the_inlet_nodes(grid):
    rows, _ = inlet_rows(grid, viscous=False)
    b = grid[0]
    for col, a in enumerate((b.x, b.y, b.z)):
        assert np.array_equal(rows[:, col], np.asarray(a, dtype=float)[0].ravel())


def test_file_has_su2s_header(tmp_path, grid):
    write_inlet_profile(grid, tmp_path / "inlet.dat", viscous=True)
    lines = (tmp_path / "inlet.dat").read_text().splitlines()
    assert lines[0] == "NMARK= 1" and lines[1] == "MARKER_TAG= inlet"
    assert lines[2] == f"NROW= {NJ * NK}" and lines[3] == "NCOL= 9"
    assert lines[4].startswith("# COORD-X") and len(lines) == 5 + NJ * NK
