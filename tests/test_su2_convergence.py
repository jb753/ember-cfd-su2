import numpy as np
import pytest

from ember.plugins.su2 import parse_su2_history
from ember.plugins.su2._convergence import pooled_residuals

_RMS = ["rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]"]


def _write_zone_history(path, n, rms):
    """SU2 pads and quotes its column names; the values are right-aligned."""
    cols = ["Time_Iter", "Outer_Iter", "Inner_Iter"] + _RMS
    lines = [",".join(f'"{c:>12}"' for c in cols)]
    for i in range(n):
        vals = [0, i, 0] + [r - 0.1 * i for r in rms]
        lines.append(",".join(f"{v:>14.8g}" for v in vals))
    path.write_text("\n".join(lines) + "\n")


def _write_turbo_history(path, n, nz, drop=None, dt=None):
    """The multizone run.csv, with SU2's trailing separators.

    With ``dt``, also the wall time, which SU2 writes twice under one name.
    """
    names, vals = ["Time_Iter", "Outer_Iter", "Inner_Iter"], [0, 0, 0]
    n_time = 0 if dt is None else 2
    names += ["Time(sec)"] * n_time
    for iz in range(nz):
        for side in ("In", "Out"):
            for q, v in (("MassFlow", 1.16), ("TotPressure", 1e5), ("TotTemperature", 300.0)):
                name = f"{q}{side}_{iz + 1}[{nz - 1}]"
                if name.split("[")[0] != drop:
                    names.append(name)
                    vals.append(v)
    lines = [",".join(f'"{c}"' for c in names) + ","]
    for i in range(n):
        t = [dt * (i + 1)] * n_time if n_time else []
        lines.append(",".join(f"{v:>14.8g}" for v in [0, i, 0] + t + vals[3:]) + ",")
    path.write_text("\n".join(lines) + "\n")


def _histories(tmp_path, grid, n=5, drop=None, dt=None):
    nz = len(grid)
    for iz in range(nz):
        _write_zone_history(tmp_path / f"history_{iz}.csv", n, [-6.0, -5.0, -5.5, -4.0, -3.0])
    _write_turbo_history(tmp_path / "run.csv", n, nz, drop=drop, dt=dt)


def test_history_length_and_residuals(tmp_path, one_row):
    _histories(tmp_path, one_row)
    hist = parse_su2_history(tmp_path, one_row)
    assert hist.i_log + 1 == 5
    # log10 -> linear; one zone pools to itself
    assert np.isclose(hist.residual[0, 0], 1e-6)
    assert np.isclose(hist.residual[4, 4], 10 ** (-3.0 - 0.4))


def test_momentum_residuals_are_put_in_embers_axis_order(tmp_path, one_row):
    # SU2's (U, V, W) lie along ember's (y, z, x).
    _histories(tmp_path, one_row)
    r = np.log10(parse_su2_history(tmp_path, one_row).residual[0])
    assert np.allclose(r[1:4], [-4.0, -5.0, -5.5])


def test_zones_pool_as_one_rms_over_every_node():
    z0 = {k: np.array([-2.0]) for k in _RMS}
    z1 = {k: np.array([-4.0]) for k in _RMS}
    got = pooled_residuals([z0, z1], [300, 100])[0, 0]
    assert got == pytest.approx(np.sqrt((300 * 1e-4 + 100 * 1e-8) / 400))


def test_two_rows_give_four_stations_with_annulus_mass_flow(tmp_path, two_row):
    _histories(tmp_path, two_row)
    hist = parse_su2_history(tmp_path, two_row)
    assert hist.mdot_nd.shape[1] == 4
    assert (hist.mdot_nd > 0).all()
    assert np.allclose(hist.mdot_nd[:, 0], hist.mdot_nd[:, -1])
    assert np.isfinite(hist.ho_nd).all() and np.isfinite(hist.s_nd).all()


def test_wall_time_is_recorded(tmp_path, two_row):
    _histories(tmp_path, two_row, dt=0.25)
    hist = parse_su2_history(tmp_path, two_row)
    # ember's history holds milliseconds
    assert np.allclose(hist.time, [250.0, 500.0, 750.0, 1000.0, 1250.0])
    assert hist.tpnps == pytest.approx(0.25 / hist.n_node * 1e6, rel=1e-5)


def test_history_without_wall_time_still_reads(tmp_path, one_row):
    _histories(tmp_path, one_row)
    hist = parse_su2_history(tmp_path, one_row)
    assert np.isnan(hist.time).all()
    assert np.isfinite(hist.residual).all()


def test_missing_turbo_columns_are_named(tmp_path, two_row):
    _histories(tmp_path, two_row, drop="MassFlowIn_2")
    with pytest.raises(ValueError, match="MassFlowIn_2"):
        parse_su2_history(tmp_path, two_row)


def test_empty_history_raises(tmp_path, one_row):
    (tmp_path / "history_0.csv").write_text('"Inner_Iter"\n')
    with pytest.raises(ValueError, match="No completed iterations"):
        parse_su2_history(tmp_path, one_row)
