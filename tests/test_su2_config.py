import re

import numpy as np

import pytest

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver
from ember.plugins.su2._config import config_text


@pytest.fixture
def grid():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5)


def test_boundary_conditions_come_from_the_grid(grid):
    text = config_text(grid, SU2Solver())
    m = re.search(r"MARKER_INLET= \( inlet, (\S+), (\S+), 1.0, 0.0, 0.0 \)", text)
    To, Po = float(m.group(1).rstrip(",")), float(m.group(2).rstrip(","))
    assert To == pytest.approx(300.0, rel=1e-6) and Po == pytest.approx(1e5, rel=1e-6)
    assert "MARKER_OUTLET= ( outlet," in text
    assert "MARKER_ANALYZE= ( inlet, outlet )" in text


def test_viscous_and_inviscid_walls(grid):
    assert "MARKER_EULER= ( wall )" in config_text(grid, SU2Solver(inviscid=True))
    visc = config_text(grid, SU2Solver())
    assert "SOLVER= RANS" in visc and "MARKER_HEATFLUX= ( wall, 0.0 )" in visc
    assert "MARKER_WALL_FUNCTIONS" in visc
    assert "MARKER_WALL_FUNCTIONS" not in config_text(grid, SU2Solver(wall_function=False))


def test_settings_reach_the_config(grid):
    text = config_text(grid, SU2Solver(cfl=2.5, n_step=77))
    assert "CFL_NUMBER= 2.5" in text and "ITER= 77" in text


def test_swirling_inlet_is_accepted_and_given_as_a_profile(grid):
    grid.patches.inlet[0].set_Alpha(20.0)
    text = config_text(grid, SU2Solver())
    assert "SPECIFIED_INLET_PROFILE= YES" in text
    assert "INLET_FILENAME= inlet.dat" in text


def test_run_starts_from_the_restart_file(grid):
    text = config_text(grid, SU2Solver())
    assert "RESTART_SOL= YES" in text and "READ_BINARY_RESTART= NO" in text
    assert "SOLUTION_FILENAME= solution_flow" in text


def test_periodic_duct_gets_a_periodic_pair_in_degrees():
    grid = build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5, periodic_k="full")
    text = config_text(grid, SU2Solver(inviscid=True))
    m = re.search(
        r"MARKER_PERIODIC= \( periodic_k0, periodic_k1, 0.0, 0.0, 0.0, (\S+), 0.0, 0.0", text
    )
    assert m is not None
    nb = float(np.mean(grid[0].Nb))
    # One pitch, in degrees, negative: k0 to k1 raises theta (see _config).
    assert float(m.group(1)) == pytest.approx(-360.0 / nb, rel=1e-6)


def test_closed_duct_has_no_periodic_line(grid):
    assert "MARKER_PERIODIC" not in config_text(grid, SU2Solver())
