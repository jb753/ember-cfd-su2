import numpy as np
import pytest

from ember.plugins.su2 import SU2Solver


@pytest.fixture(params=["one_row", "two_row"])
def grid(request):
    return request.getfixturevalue(request.param)


def _solver(mock_su2, **kw):
    return SU2Solver(executable=mock_su2, inviscid=True, n_step=4, **kw)


def test_happy_run_returns_history_and_sets_grid(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.i_log + 1 == 4
    assert not hist.diverged
    for b in grid:
        assert np.allclose(b.P, 94000.0, rtol=1e-4)
        assert np.allclose(b.Vx, 100.0, rtol=1e-4)
    assert (tmp_path / "mesh.su2").exists() and (tmp_path / "run.cfg").exists()
    for iz in range(len(grid)):
        assert (tmp_path / f"zone_{iz}.cfg").exists()
        # The grid's own state is written as the file SU2 starts from.
        assert (tmp_path / f"solution_flow_{iz}.csv").exists()


def test_divergence_returns_marked_history_and_leaves_grid(
    tmp_path, grid, monkeypatch, mock_su2
):
    monkeypatch.setenv("MOCK_SU2_MODE", "diverge")
    P_before = [np.array(b.P) for b in grid]
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.diverged
    for b, P in zip(grid, P_before):
        assert np.array_equal(b.P, P)


def test_non_finite_solution_is_a_diverged_run(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "nan")
    hist = _solver(mock_su2).run(grid, tmp_path)
    assert hist.diverged


def test_other_failure_raises_with_log_tail(tmp_path, one_row, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "error")
    with pytest.raises(RuntimeError, match="unknown option FOO"):
        _solver(mock_su2).run(one_row, tmp_path)


def test_run_needs_a_workdir(one_row, mock_su2):
    with pytest.raises(ValueError, match="workdir"):
        _solver(mock_su2).run(one_row)


def test_second_run_keeps_the_first_log(tmp_path, one_row, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    s = _solver(mock_su2)
    s.run(one_row, tmp_path)
    s.run(one_row, tmp_path)
    assert (tmp_path / "log_000.txt").exists() and (tmp_path / "log.txt").exists()


def test_soft_lowers_cfl_on_a_copy():
    s = SU2Solver(cfl=5.0)
    assert s.soft().cfl == 1.0 and s.cfl == 5.0
    assert SU2Solver(cfl=0.5).soft().cfl == 0.5


def test_soft_takes_its_own_march_length():
    assert SU2Solver(n_step=1000).soft().n_step == 1000
    assert SU2Solver(n_step=1000).soft(n_step=200).n_step == 200


def test_bad_periodic_match_raises_even_though_su2_exits_zero(
    tmp_path, one_row, monkeypatch, mock_su2
):
    monkeypatch.setenv("MOCK_SU2_MODE", "badmatch")
    P_before = np.array(one_row[0].P)
    with pytest.raises(RuntimeError, match="periodic markers") as err:
        _solver(mock_su2).run(one_row, tmp_path)
    assert "0.111" in str(err.value)  # the worst distance SU2 reported
    assert np.array_equal(one_row[0].P, P_before)  # the solution was not read in


def test_spanwise_inlet_writes_the_zone_profile_file(tmp_path, grid, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    nj = grid[0].shape[1]
    grid.patches.inlet[0].set_Alpha(np.linspace(0.0, 10.0, nj).reshape(1, nj, 1))
    _solver(mock_su2).run(grid, tmp_path)
    assert (tmp_path / "inlet_0.dat").exists()


def test_uniform_inlet_leaves_no_stale_profile(tmp_path, one_row, monkeypatch, mock_su2):
    monkeypatch.setenv("MOCK_SU2_MODE", "happy")
    (tmp_path / "inlet_0.dat").write_text("old")
    _solver(mock_su2).run(one_row, tmp_path)
    assert not (tmp_path / "inlet_0.dat").exists()
