import re

import numpy as np
import pytest

from conftest import two_row_duct
from ember.plugins.su2 import SU2Solver
from ember.plugins.su2._config import config_texts


def _giles(text):
    """MARKER_GILES as {marker: [kind, values...]}."""
    body = re.search(r"MARKER_GILES= \((.*)\)", text).group(1)
    items = [s.strip() for s in body.split(",")]
    out = {}
    for k in range(0, len(items), 9):
        out[items[k]] = [items[k + 1]] + [float(v) for v in items[k + 2 : k + 9]]
    return out


def test_one_row_is_one_zone_with_giles_inlet_and_outlet(one_row):
    master, zones = config_texts(one_row, SU2Solver(inviscid=True))
    assert "MULTIZONE= YES" in master and "CONFIG_LIST= (zone_0.cfg)" in master
    assert zones == ["GRID_MOVEMENT= NONE\n"]
    assert "MARKER_TURBOMACHINERY= (inlet, outlet)" in master
    assert "MARKER_MIXINGPLANE_INTERFACE" not in master
    g = _giles(master)
    kind, Po, To = g["inlet"][:3]
    assert kind == "TOTAL_CONDITIONS_PT"
    assert Po == pytest.approx(1e5, rel=1e-6) and To == pytest.approx(300.0, rel=1e-6)
    assert g["outlet"][0] == "STATIC_PRESSURE"
    # SU2 needs the last zone's turbo group named for a single zone too.
    assert "HISTORY_OUTPUT= (ITER, WALL_TIME, RMS_RES, TURBO_PERF[0])" in master


def test_two_rows_are_joined_by_a_mixing_plane(two_row):
    master, zones = config_texts(two_row, SU2Solver(inviscid=True))
    assert "CONFIG_LIST= (zone_0.cfg, zone_1.cfg)" in master
    assert "MARKER_TURBOMACHINERY= (inlet, mix_out_0, mix_in_1, outlet)" in master
    assert "MARKER_ZONE_INTERFACE= (mix_out_0, mix_in_1)" in master
    assert "MARKER_MIXINGPLANE_INTERFACE= (mix_out_0, mix_in_1)" in master
    g = _giles(master)
    assert g["mix_out_0"][0] == "MIXING_OUT" and g["mix_in_1"][0] == "MIXING_IN"
    assert "TURBOMACHINERY_KIND= AXIAL AXIAL" in master
    assert "TURBO_PERF[1]" in master


def test_rotating_row_turns_about_su2_z_with_embers_sign(two_row):
    _, zones = config_texts(two_row, SU2Solver(inviscid=True))
    assert zones[0] == "GRID_MOVEMENT= NONE\n"
    assert "GRID_MOVEMENT= ROTATING_FRAME" in zones[1]
    assert "ROTATION_RATE= 0.0 0.0 100.0" in zones[1]


def test_inlet_swirl_is_the_giles_flow_direction():
    grid = two_row_duct(Alpha=20.0)
    g = _giles(config_texts(grid, SU2Solver(inviscid=True))[0])
    d0, d1, d2 = g["inlet"][3:6]
    assert np.degrees(np.arctan(d1 / d0)) == pytest.approx(20.0, rel=1e-6)
    assert d2 == 0.0


def test_spanwise_inlet_profile_is_a_profile_marker_inlet(one_row):
    inlet = one_row.patches.inlet[0]
    nj = one_row[0].shape[1]
    inlet.set_Alpha(np.linspace(0.0, 10.0, nj).reshape(1, nj, 1))
    master, _ = config_texts(one_row, SU2Solver())
    assert "inlet" not in _giles(master)
    assert re.search(r"MARKER_INLET= \(inlet, ", master)
    assert "SPECIFIED_INLET_PROFILE= YES" in master
    assert "INLET_FILENAME= inlet.dat" in master
    # Still the zone's turbo inflow.
    assert "MARKER_TURBOMACHINERY= (inlet, outlet)" in master


def test_uniform_inlet_has_no_profile(one_row):
    master, _ = config_texts(one_row, SU2Solver())
    assert "MARKER_INLET" not in master and "SPECIFIED_INLET_PROFILE" not in master


def test_radial_equilibrium_outlet_passes_the_set_pressure():
    """SU2 holds it at mid-span and ember at the hub, so it is not converted."""
    grid = two_row_duct()
    outlet = grid.patches.outlet[0]
    P_set = float(np.mean(outlet.P))
    outlet.set_adjustment()
    # Swirl in the outlet block's flow, so that ember's own profile is not flat.
    b = grid[-1]
    b.set_Vt(np.asarray(b.Vx) * np.tan(np.radians(20.0)))
    grid.update_bconds()
    assert np.ptp(outlet.P) > 1e-3 * P_set
    kind, P = _giles(config_texts(grid, SU2Solver())[0])["outlet"][:2]
    assert kind == "RADIAL_EQUILIBRIUM"
    assert P == pytest.approx(P_set, rel=1e-6)


def test_outlet_without_adjustment_is_static_pressure(one_row):
    assert _giles(config_texts(one_row, SU2Solver())[0])["outlet"][0] == "STATIC_PRESSURE"


def test_periodic_pairs_in_zone_order_in_degrees_about_z(two_row):
    master, _ = config_texts(two_row, SU2Solver(inviscid=True))
    pairs = re.findall(
        r"periodic_lo_(\d), periodic_hi_\1, 0.0, 0.0, 0.0, 0.0, 0.0, (\S+), 0.0, 0.0, 0.0",
        master,
    )
    assert [p[0] for p in pairs] == ["0", "1"]
    for iz, (_, ang) in enumerate(pairs):
        nb = float(np.mean(two_row[iz].Nb))
        # lo to hi raises theta, which is the angle about +Z in SU2's frame.
        assert float(ang.rstrip(",")) == pytest.approx(360.0 / nb, rel=1e-6)


def test_viscous_and_inviscid_walls(two_row):
    inv = config_texts(two_row, SU2Solver(inviscid=True))[0]
    assert "MARKER_EULER= (wall_0, wall_1)" in inv
    visc = config_texts(two_row, SU2Solver())[0]
    assert "SOLVER= RANS" in visc and "MARKER_HEATFLUX= (wall_0, 0.0, wall_1, 0.0)" in visc
    assert "WALLMODEL_MAXITER= 1000" in visc
    assert "MARKER_WALL_FUNCTIONS" in visc and "TURBULENT_MIXINGPLANE= YES" in visc
    nowf = config_texts(two_row, SU2Solver(wall_function=False))[0]
    assert "MARKER_WALL_FUNCTIONS" not in nowf and "WALLMODEL" not in nowf


def test_settings_reach_the_config(one_row):
    master, _ = config_texts(one_row, SU2Solver(cfl=2.5, n_step=77))
    assert "CFL_NUMBER= 2.5" in master and "OUTER_ITER= 77" in master


def test_limiter_is_off_unless_asked_for(one_row):
    assert "SLOPE_LIMITER_FLOW= NONE" in config_texts(one_row, SU2Solver())[0]
    on = config_texts(one_row, SU2Solver(limiter=True))[0]
    assert "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN" in on


def test_run_starts_from_the_restart_files(one_row):
    master, _ = config_texts(one_row, SU2Solver())
    assert "RESTART_SOL= YES" in master and "READ_BINARY_RESTART= NO" in master
    assert "SOLUTION_FILENAME= solution_flow" in master
