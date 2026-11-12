import numpy as np
import pytest

from ember.cases import build_duct_grid
from ember.plugins.su2 import parse_su2_history

# SU2 pads and quotes its column names; the values are right-aligned.
_COLS = [
    "Time_Iter", "Outer_Iter", "Inner_Iter",
    "rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]",
    "Avg_Massflow", "Avg_TotalTemp", "Avg_TotalPress",
    "Avg_Massflow(inlet)", "Avg_Massflow(outlet)",
    "Avg_TotalTemp(inlet)", "Avg_TotalTemp(outlet)",
    "Avg_TotalPress(inlet)", "Avg_TotalPress(outlet)",
]  # fmt: skip


def _write_history(path, n, drop=None):
    cols = [c for c in _COLS if c != drop]
    lines = [",".join(f'"{c:>12}"' for c in cols)]
    for i in range(n):
        vals = {
            "Time_Iter": 0, "Outer_Iter": 0, "Inner_Iter": i,
            "rms[Rho]": -6.0 - 0.1 * i, "rms[RhoU]": -5.0, "rms[RhoV]": -5.5,
            "rms[RhoW]": -5.5, "rms[RhoE]": -3.0 - 0.05 * i,
            "Avg_Massflow": 0.0, "Avg_TotalTemp": 600.0, "Avg_TotalPress": 2e5,
            "Avg_Massflow(inlet)": 1.16, "Avg_Massflow(outlet)": -1.16,
            "Avg_TotalTemp(inlet)": 300.0, "Avg_TotalTemp(outlet)": 300.0,
            "Avg_TotalPress(inlet)": 1e5, "Avg_TotalPress(outlet)": 9.9e4,
        }  # fmt: skip
        lines.append(",".join(f"{vals[c]:>14.8g}" for c in cols))
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def grid():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5)


def test_history_length_and_residuals(tmp_path, grid):
    _write_history(tmp_path / "history.csv", 5)
    hist = parse_su2_history(tmp_path / "history.csv", grid)
    assert hist.i_log + 1 == 5
    # log10 -> linear
    assert np.isclose(hist.residual[0, 0], 1e-6)
    assert np.isclose(hist.residual[4, 4], 10 ** (-3.0 - 0.2))


def test_mass_flow_is_positive_at_both_ends(tmp_path, grid):
    _write_history(tmp_path / "history.csv", 3)
    hist = parse_su2_history(tmp_path / "history.csv", grid)
    assert (hist.mdot_nd[:, 0] > 0).all()
    assert np.allclose(hist.mdot_nd[:, 0], hist.mdot_nd[:, -1])


def test_missing_surface_columns_are_named(tmp_path, grid):
    _write_history(tmp_path / "history.csv", 3, drop="Avg_Massflow(inlet)")
    with pytest.raises(ValueError, match=r"Avg_Massflow\(inlet\)"):
        parse_su2_history(tmp_path / "history.csv", grid)


def test_empty_history_raises(tmp_path, grid):
    (tmp_path / "history.csv").write_text('"Inner_Iter"\n')
    with pytest.raises(ValueError, match="No completed iterations"):
        parse_su2_history(tmp_path / "history.csv", grid)
