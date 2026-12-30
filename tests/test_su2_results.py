import numpy as np
import pytest

from ember.grid import DivergenceError
from ember.plugins.su2 import read_solution
from ember.plugins.su2._mesh import su2_coords, to_su2
from ember.plugins.su2._results import write_restart
from ember.plugins.su2._zone import grid_zones

_COLS = ["PointID", "x", "y", "z", "Density", "Momentum_x", "Momentum_y",
         "Momentum_z", "Energy"]  # fmt: skip


def _write_zone(path, zone, rho, P, V, extra=None):
    """A restart file in SU2's axes for one zone, V given in ember's (x, y, z),
    at the coordinates SU2 is given."""
    block = zone.blocks[0]
    gamma = float(np.mean(block.cp) / np.mean(block.cv))
    n = zone.n_point
    rho, P = np.broadcast_to(rho, n), np.broadcast_to(P, n)
    V = np.broadcast_to(V, (n, 3))
    E = P / (gamma - 1) + 0.5 * rho * (V**2).sum(axis=1)
    X, Y, Z = su2_coords(zone)
    MX, MY, MZ = to_su2(*(rho * V[:, k] for k in range(3)))
    cols, rows = list(_COLS), [np.arange(n), X, Y, Z, rho, MX, MY, MZ, E]
    for name, v in (extra or {}).items():
        cols.append(name)
        rows.append(np.broadcast_to(v, n))
    np.savetxt(path, np.column_stack(rows), delimiter=",",
               header=",".join(f'"{c}"' for c in cols), comments="")  # fmt: skip


def _uniform(tmp_path, grid, P=94000.0, **kw):
    for z in grid_zones(grid):
        _write_zone(tmp_path / f"r_{z.iz}.csv", z, 1.1, P, (100.0, 0.0, 0.0), **kw)


def _random(rng, n):
    rho = 1.0 + 0.1 * rng.random(n)
    P = 9e4 + 1e3 * rng.random(n)
    V = np.column_stack(
        [100 + 10 * rng.random(n), 30 * rng.standard_normal(n), 30 * rng.standard_normal(n)]
    )
    return rho, P, V


def _flat(a):
    return np.asarray(a, dtype=float).ravel()


def test_uniform_field_reads_back_into_every_zone(tmp_path, two_row):
    _uniform(tmp_path, two_row)
    read_solution(two_row, tmp_path, "r")
    for b in two_row:
        assert np.allclose(b.Vx, 100.0, rtol=1e-4)
        assert np.allclose(b.P, 94000.0, rtol=1e-4)
        assert np.allclose(b.Vt, 0.0, atol=1e-3)


def test_non_symmetric_field_lands_on_the_right_nodes(tmp_path, two_row):
    """A random field with swirl and radial velocity must come back node for
    node, through SU2's axes. The duct sector is symmetric about z = 0, which
    is exactly where matching nodes by coordinates goes wrong."""
    rng = np.random.default_rng(0)
    fields = []
    for z in grid_zones(two_row):
        f = _random(rng, z.n_point)
        fields.append(f)
        _write_zone(tmp_path / f"r_{z.iz}.csv", z, *f)
    read_solution(two_row, tmp_path, "r")
    for b, (rho, P, V) in zip(two_row, fields):
        assert np.allclose(_flat(b.rho), rho, rtol=1e-5)
        assert np.allclose(_flat(b.P), P, rtol=1e-5)
        for k, comp in enumerate(("Vx", "Vy", "Vz")):
            assert np.allclose(_flat(getattr(b, comp)), V[:, k], atol=1e-3), comp


def test_rotating_zone_grid_velocity_columns_are_ignored(tmp_path, two_row):
    _uniform(tmp_path, two_row, extra={"Grid_Velocity_x": 5.0})
    read_solution(two_row, tmp_path, "r")
    assert np.allclose(two_row[1].Vx, 100.0, rtol=1e-4)


def test_turbulent_viscosity_from_nu_tilde(tmp_path, one_row):
    # nu_tilde >> nu, so fv1 -> 1 and mu_turb -> rho * nu_tilde.
    _uniform(tmp_path, one_row, extra={"Nu_Tilde": 1e-2})
    read_solution(one_row, tmp_path, "r")
    assert np.allclose(one_row[0].mu_turb, 1.1 * 1e-2, rtol=1e-3)


@pytest.mark.parametrize("P", [float("nan"), -1.0])
def test_bad_state_is_divergence(tmp_path, one_row, P):
    _uniform(tmp_path, one_row, P=P)
    with pytest.raises(DivergenceError):
        read_solution(one_row, tmp_path, "r")


def test_failure_in_one_zone_leaves_every_block_alone(tmp_path, two_row):
    z0, z1 = grid_zones(two_row)
    _write_zone(tmp_path / "r_0.csv", z0, 1.1, 94000.0, (100.0, 0.0, 0.0))
    _write_zone(tmp_path / "r_1.csv", z1, 1.1, float("nan"), (100.0, 0.0, 0.0))
    before = np.array(two_row[0].P)
    with pytest.raises(DivergenceError):
        read_solution(two_row, tmp_path, "r")
    assert np.array_equal(two_row[0].P, before)


def test_points_not_in_the_zones_order_are_refused(tmp_path, one_row):
    _uniform(tmp_path, one_row)
    d = np.loadtxt(tmp_path / "r_0.csv", delimiter=",", skiprows=1)[::-1]
    np.savetxt(tmp_path / "r_0.csv", d, delimiter=",",
               header=",".join(f'"{c}"' for c in _COLS), comments="")  # fmt: skip
    with pytest.raises(ValueError, match="not the zone's points in order"):
        read_solution(one_row, tmp_path, "r")


def _set_random(tmp_path, grid, seed=0):
    rng = np.random.default_rng(seed)
    for z in grid_zones(grid):
        _write_zone(tmp_path / f"in_{z.iz}.csv", z, *_random(rng, z.n_point))
    read_solution(grid, tmp_path, "in")


@pytest.mark.parametrize("name", ["two_row", "stepped"])
def test_write_then_read_returns_the_same_state(tmp_path, request, name):
    # With several blocks this also needs every copy of a shared node to have
    # been given the same value.
    grid = request.getfixturevalue(name)
    _set_random(tmp_path, grid)
    keys = ("rho", "P", "Vx", "Vy", "Vz")
    before = [{k: np.array(getattr(b, k), dtype=float) for k in keys} for b in grid]

    write_restart(grid, tmp_path, "start")
    for b in grid:
        b.set_P_rho(np.full(b.shape, 1e5, np.float32), np.full(b.shape, 1.2, np.float32))
    read_solution(grid, tmp_path, "start")

    for b, ref in zip(grid, before):
        for k, v in ref.items():
            got = np.asarray(getattr(b, k), dtype=float)
            assert np.allclose(got, v, rtol=1e-4, atol=1e-2), k


def test_restart_has_su2_columns_axes_and_block_order(tmp_path, two_row):
    write_restart(two_row, tmp_path, "start")
    for z, b in zip(grid_zones(two_row), two_row):
        path = tmp_path / f"start_{z.iz}.csv"
        with open(path) as f:
            names = [n.strip('"') for n in f.readline().strip().split(",")]
        assert names == _COLS
        d = np.loadtxt(path, delimiter=",", skiprows=1)
        assert (d[:, 0] == np.arange(len(d))).all()
        # SU2's Z is ember's x, the machine axis, and the points are the ones
        # in the mesh.
        assert np.allclose(d[:, 1:4], np.column_stack(su2_coords(z)), rtol=0, atol=1e-12)
        assert np.allclose(d[:, 3], _flat(b.x))
        assert np.allclose(d[:, 7] / d[:, 4], _flat(b.Vx))


def test_viscous_restart_carries_nu_tilde_that_inverts_back(tmp_path, one_row):
    _set_random(tmp_path, one_row)
    b = one_row[0]
    mu_t = np.linspace(1e-6, 5e-3, np.asarray(b.x).size).reshape(b.shape).astype(np.float32)
    b.set_mu_turb(mu_t)
    write_restart(one_row, tmp_path, "start", viscous=True)
    read_solution(one_row, tmp_path, "start")
    assert np.allclose(np.asarray(b.mu_turb, dtype=float), mu_t, rtol=1e-3, atol=1e-8)
