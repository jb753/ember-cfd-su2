import numpy as np
import pytest

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver


@pytest.fixture
def grid():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5)


def _solver(mock_su2, **kw):
    return SU2Solver(executable=mock_su2, inviscid=True, n_step=4, **kw)


def test_happy_run_returns_history_and_sets_grid(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.i_log + 1 == 4
    assert not hist.diverged
    assert np.allclose(grid[0].P, 94000.0, rtol=1e-4)
    assert (tmp_path / "mesh.su2").exists() and (tmp_path / "run.cfg").exists()


def test_divergence_returns_marked_history_and_leaves_grid(
    tmp_path, grid, monkeypatch, mock_su2
):
    monkeypatch.setenv("MOCK_SU2_MODE", "diverge")
    P_before = np.array(grid[0].P)
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.diverged
    assert np.array_equal(grid[0].P, P_before)


def test_non_finite_solution_is_a_diverged_run(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "nan")
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.diverged


def test_other_failure_raises_with_log_tail(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "error")
    with pytest.raises(RuntimeError, match="unknown option FOO"):
        _solver(mock_su2).run(grid, tmp_path)


def test_run_needs_a_workdir(grid, mock_su2):
    with pytest.raises(ValueError, match="workdir"):
        _solver(mock_su2).run(grid)


def test_second_run_keeps_the_first_log(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    s = _solver(mock_su2)
    s.run(grid, tmp_path)
    s.run(grid, tmp_path)
    assert (tmp_path / "log_000.txt").exists() and (tmp_path / "log.txt").exists()


def test_soft_lowers_cfl_on_a_copy():
    s = SU2Solver(cfl=5.0)
    assert s.soft().cfl == 1.0 and s.cfl == 5.0
    assert SU2Solver(cfl=0.5).soft().cfl == 0.5


def test_run_writes_the_grids_state_as_the_start_file(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    _solver(mock_su2).run(grid, tmp_path)
    assert (tmp_path / "solution_flow.csv").exists()


def test_bad_periodic_match_raises_even_though_su2_exits_zero(
    tmp_path, grid, monkeypatch, mock_su2
):
    monkeypatch.setenv("MOCK_SU2_MODE", "badmatch")
    P_before = np.array(grid[0].P)
    with pytest.raises(RuntimeError, match="periodic markers") as err:
        _solver(mock_su2).run(grid, tmp_path)
    assert "0.111" in str(err.value)  # the worst distance SU2 reported
    assert np.array_equal(grid[0].P, P_before)  # the solution was not read in


def test_run_writes_the_inlet_profile(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    _solver(mock_su2).run(grid, tmp_path)
    assert (tmp_path / "inlet.dat").exists()
