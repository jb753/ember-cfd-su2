import numpy as np
import pytest

from ember.cases import build_duct_grid
from ember.grid import DivergenceError
from ember.plugins.su2 import read_solution, write_su2_mesh


@pytest.fixture
def grid():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5)


def _write_restart(path, grid, rho=1.1, Vx=100.0, P=94000.0, nu_tilde=None):
    b = grid[0]
    gamma = float(np.mean(b.cp) / np.mean(b.cv))
    E = P / (gamma - 1) + 0.5 * rho * Vx**2
    x, y, z = (np.asarray(a).ravel() for a in (b.x, b.y, b.z))
    cols = ["PointID", "x", "y", "z", "Density", "Momentum_x", "Momentum_y",
            "Momentum_z", "Energy"]  # fmt: skip
    rows = [np.arange(len(x)), x, y, z, np.full(len(x), rho),
            np.full(len(x), rho * Vx), np.zeros(len(x)), np.zeros(len(x)),
            np.full(len(x), E)]  # fmt: skip
    if nu_tilde is not None:
        cols.append("Nu_Tilde")
        rows.append(np.full(len(x), nu_tilde))
    header = ",".join(f'"{c}"' for c in cols)
    np.savetxt(path, np.column_stack(rows), delimiter=",", header=header, comments="")


def test_uniform_field_reads_back(tmp_path, grid):
    _write_restart(tmp_path / "r.csv", grid)
    read_solution(grid, tmp_path / "r.csv")
    b = grid[0]
    assert np.allclose(b.Vx, 100.0, rtol=1e-4)
    assert np.allclose(b.P, 94000.0, rtol=1e-4)
    assert np.allclose(b.rho, 1.1, rtol=1e-4)
    assert np.allclose(b.Vt, 0.0, atol=1e-3)


def test_turbulent_viscosity_from_nu_tilde(tmp_path, grid):
    # nu_tilde >> nu, so fv1 -> 1 and mu_turb -> rho * nu_tilde.
    _write_restart(tmp_path / "r.csv", grid, nu_tilde=1e-2)
    read_solution(grid, tmp_path / "r.csv")
    assert np.allclose(grid[0].mu_turb, 1.1 * 1e-2, rtol=1e-3)


def test_non_finite_solution_is_divergence(tmp_path, grid):
    _write_restart(tmp_path / "r.csv", grid, P=float("nan"))
    with pytest.raises(DivergenceError):
        read_solution(grid, tmp_path / "r.csv")


def test_negative_pressure_is_divergence(tmp_path, grid):
    _write_restart(tmp_path / "r.csv", grid, P=-1.0)
    with pytest.raises(DivergenceError):
        read_solution(grid, tmp_path / "r.csv")


def test_non_symmetric_field_lands_on_the_right_nodes(tmp_path, grid):
    """A random field with swirl and radial velocity must come back node for
    node. The duct sector is symmetric about z = 0, which is exactly where
    matching nodes by coordinates goes wrong."""
    b = grid[0]
    n = np.asarray(b.x).size
    rng = np.random.default_rng(0)
    rho = 1.0 + 0.1 * rng.random(n)
    P = 9e4 + 1e3 * rng.random(n)
    V = np.column_stack(
        [100 + 10 * rng.random(n), 30 * rng.standard_normal(n), 30 * rng.standard_normal(n)]
    )
    gamma = float(np.mean(b.cp) / np.mean(b.cv))
    E = P / (gamma - 1) + 0.5 * rho * (V**2).sum(axis=1)
    x, y, z = (np.asarray(a, dtype=float).ravel() for a in (b.x, b.y, b.z))
    cols = ["PointID", "x", "y", "z", "Density", "Momentum_x", "Momentum_y",
            "Momentum_z", "Energy"]  # fmt: skip
    rows = np.column_stack(
        [np.arange(n), x, y, z, rho, rho * V[:, 0], rho * V[:, 1], rho * V[:, 2], E]
    )
    np.savetxt(tmp_path / "r.csv", rows, delimiter=",",
               header=",".join(f'"{c}"' for c in cols), comments="")  # fmt: skip

    read_solution(grid, tmp_path / "r.csv")

    got = lambda a: np.asarray(a, dtype=float).ravel()  # noqa: E731
    assert np.allclose(got(b.rho), rho, rtol=1e-5)
    assert np.allclose(got(b.P), P, rtol=1e-5)
    assert np.allclose(got(b.Vx), V[:, 0], atol=1e-3)
    assert np.allclose(got(b.Vy), V[:, 1], atol=1e-3)
    assert np.allclose(got(b.Vz), V[:, 2], atol=1e-3)


def test_points_not_in_block_order_are_refused(tmp_path, grid):
    _write_restart(tmp_path / "r.csv", grid)
    d = np.loadtxt(tmp_path / "r.csv", delimiter=",", skiprows=1)
    d = d[::-1]  # same points, wrong order
    np.savetxt(tmp_path / "r.csv", d, delimiter=",",
               header='"PointID","x","y","z","Density","Momentum_x","Momentum_y",'
               '"Momentum_z","Energy"', comments="")  # fmt: skip
    with pytest.raises(ValueError, match="not the block's nodes in order"):
        read_solution(grid, tmp_path / "r.csv")


def _random_state(grid, tmp_path, seed=0):
    """Put a non-symmetric field with swirl on the grid, via a restart file."""
    b = grid[0]
    n = np.asarray(b.x).size
    rng = np.random.default_rng(seed)
    rho = 1.0 + 0.1 * rng.random(n)
    P = 9e4 + 1e3 * rng.random(n)
    V = np.column_stack(
        [100 + 10 * rng.random(n), 30 * rng.standard_normal(n), 30 * rng.standard_normal(n)]
    )
    gamma = float(np.mean(b.cp) / np.mean(b.cv))
    E = P / (gamma - 1) + 0.5 * rho * (V**2).sum(axis=1)
    x, y, z = (np.asarray(a, dtype=float).ravel() for a in (b.x, b.y, b.z))
    cols = ["PointID", "x", "y", "z", "Density", "Momentum_x", "Momentum_y",
            "Momentum_z", "Energy"]  # fmt: skip
    rows = np.column_stack(
        [np.arange(n), x, y, z, rho, rho * V[:, 0], rho * V[:, 1], rho * V[:, 2], E]
    )
    np.savetxt(tmp_path / "in.csv", rows, delimiter=",",
               header=",".join(f'"{c}"' for c in cols), comments="")  # fmt: skip
    read_solution(grid, tmp_path / "in.csv")


def test_write_then_read_returns_the_same_state(tmp_path, grid):
    from ember.plugins.su2._results import write_restart

    _random_state(grid, tmp_path)
    b = grid[0]
    before = {k: np.array(getattr(b, k), dtype=float) for k in ("rho", "P", "Vx", "Vy", "Vz")}

    write_restart(grid, tmp_path / "start.csv")
    # Scramble, then read the file back: the state must be recovered.
    b.set_P_rho(np.full(b.shape, 1e5, np.float32), np.full(b.shape, 1.2, np.float32))
    read_solution(grid, tmp_path / "start.csv")

    for k, ref in before.items():
        assert np.allclose(np.asarray(getattr(b, k), dtype=float), ref, rtol=1e-4, atol=1e-2), k


def test_restart_has_su2_columns_and_block_order(tmp_path, grid):
    from ember.plugins.su2._results import write_restart

    write_restart(grid, tmp_path / "start.csv")
    with open(tmp_path / "start.csv") as f:
        names = [n.strip('"') for n in f.readline().strip().split(",")]
    assert names == ["PointID", "x", "y", "z", "Density", "Momentum_x",
                     "Momentum_y", "Momentum_z", "Energy"]  # fmt: skip
    d = np.loadtxt(tmp_path / "start.csv", delimiter=",", skiprows=1)
    assert (d[:, 0] == np.arange(len(d))).all()
    assert np.allclose(d[:, 1], np.asarray(grid[0].x, dtype=float).ravel())


def test_viscous_restart_carries_nu_tilde_that_inverts_back(tmp_path, grid):
    from ember.plugins.su2._results import write_restart

    _random_state(grid, tmp_path)
    b = grid[0]
    mu_t = np.linspace(1e-6, 5e-3, np.asarray(b.x).size).reshape(b.shape).astype(np.float32)
    b.set_mu_turb(mu_t)
    write_restart(grid, tmp_path / "start.csv", viscous=True)
    # Reading it back goes nu_tilde -> mu_turb with the forward relation.
    read_solution(grid, tmp_path / "start.csv")
    assert np.allclose(np.asarray(b.mu_turb, dtype=float), mu_t, rtol=1e-3, atol=1e-8)

