"""Reconstruct an ember ConvergenceHistory from SU2's multizone histories.

Same shape as the Turbostream parsers: the history is sized with
:meth:`~ember.convergence_history.ConvergenceHistory.from_grid` and filled a
step at a time through ``record_convergence``, the grid supplying the fluid and
reference scales that the dimensional history never records.

Two kinds of file are read, both written with ``WRT_ZONE_HIST= YES`` and
``HISTORY_OUTPUT= (ITER, WALL_TIME, RMS_RES, TURBO_PERF)``:

* each zone's ``history_<z>.csv`` carries that zone's rms residuals
  ``rms[Rho]`` ... ``rms[RhoE]``, as log10;
* the multizone ``run.csv`` (named after the config) carries the mixed-out
  state at each zone's inflow and outflow, ``MassFlowIn_<z+1>[..]``,
  ``TotPressureOut_<z+1>[..]`` and so on, zones numbered from one. The
  bracketed suffix is the zone SU2 files the turbo output under; it is
  ignored. ``Time(sec)`` is the wall time since SU2 began to march, which
  leaves out reading the mesh and setting up. The column of that name in a
  zone's own history is not used: its clock starts again every iteration.

Residuals. SU2 computes each zone's rms as ``sqrt(sum r^2 / n_point)`` over
that zone's nodes and reports no combined value. ember holds one residual per
conserved variable, so the zones are pooled by the same definition taken over
every point of the mesh, ``sqrt(sum_z n_z rms_z^2 / sum_z n_z)``. The momentum
components are SU2's Cartesian ones and are put in ember's axis order first
(see :func:`ember.plugins.su2._mesh.to_su2`).

Stations. ember numbers two per row, inflow then outflow, so zone ``z`` gives
stations ``2z`` and ``2z + 1``.
"""

import re

import numpy as np

from ember.convergence_history import ConvergenceHistory
from ember.grid import ConvergenceStep

from ember.plugins.su2._config import CFG_NAME, HISTORY_NAME
from ember.plugins.su2._zone import grid_zones

# In ember's axis order: SU2's (U, V, W) are along (X, Y, Z) = (y, -z, x).
_RESIDUAL_COLUMNS = ("rms[Rho]", "rms[RhoW]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]")

_TURBO_QUANTITIES = ("MassFlow", "TotPressure", "TotTemperature")
_TIME_COLUMN = "Time(sec)"
_re_turbo = re.compile(r"^(MassFlow|TotPressure|TotTemperature)(In|Out)_(\d+)\[\d+\]$")


def _read_columns(filename):
    """Read an SU2 history CSV into ``{stripped column name: float array}``."""
    with open(filename) as f:
        header = f.readline()
        names = [n.strip().strip('"').strip() for n in header.split(",")]
        rows = [line.rstrip().rstrip(",").split(",") for line in f if line.strip()]
    # SU2 ends the turbo history's lines with a separator.
    names = [n for n in names if n]
    if not rows:
        raise ValueError(f"No completed iterations found in SU2 history {filename}")
    data = np.array(rows, dtype=float)
    if data.shape[1] != len(names):
        raise ValueError(f"SU2 history {filename} has ragged rows")
    return dict(zip(names, data.T))


def zone_history_path(workdir, iz):
    return workdir / f"{HISTORY_NAME}_{iz}.csv"


def turbo_history_path(workdir):
    return workdir / f"{CFG_NAME.rsplit('.', 1)[0]}.csv"


def _turbo_columns(cols, filename, nz):
    """``{(quantity, 'In'|'Out', zone): values}`` from the multizone history's columns."""
    out = {}
    for name, values in cols.items():
        m = _re_turbo.match(name)
        if m:
            out[(m.group(1), m.group(2), int(m.group(3)) - 1)] = values
    missing = [
        f"{q}{side}_{iz + 1}"
        for iz in range(nz)
        for side in ("In", "Out")
        for q in _TURBO_QUANTITIES
        if (q, side, iz) not in out
    ]
    if missing:
        raise ValueError(
            f"SU2 history {filename} lacks columns {missing}; the run must set "
            "MARKER_TURBOMACHINERY and HISTORY_OUTPUT TURBO_PERF."
        )
    return out


def pooled_residuals(zone_cols, n_points):
    """Pool the zones' log10 rms residuals into one linear rms per variable.

    ``zone_cols`` holds each zone's columns and ``n_points`` its node count;
    the result has shape ``(n_step, 5)`` in ember's variable order.
    """
    n = min(len(c["rms[Rho]"]) for c in zone_cols)
    w = np.asarray(n_points, dtype=float)
    sq = sum(
        wz * np.column_stack([10.0 ** c[k][:n] for k in _RESIDUAL_COLUMNS]) ** 2
        for wz, c in zip(w, zone_cols)
    )
    return np.sqrt(sq / w.sum())


def parse_su2_history(workdir, grid, zones=None):
    """Reconstruct a ConvergenceHistory from the SU2 histories in ``workdir``.

    The history's time is NaN if ``run.csv`` has no wall times.

    Parameters
    ----------
    workdir : Path
        The run directory, holding ``history_<z>.csv`` and ``run.csv``.
    grid : ember.grid.Grid
        The grid that was solved, supplying the fluid and reference scales and
        the blade counts that convert one passage's mass flow to the whole
        annulus.
    zones : list of Zone, optional
        The grid's zones, if already made.

    Raises
    ------
    ValueError
        If a file has no iterations, or lacks a column that is needed.
    """
    zones = grid_zones(grid) if zones is None else zones
    nz = len(zones)

    zone_cols = []
    for iz in range(nz):
        path = zone_history_path(workdir, iz)
        cols = _read_columns(path)
        missing = [c for c in _RESIDUAL_COLUMNS if c not in cols]
        if missing:
            raise ValueError(
                f"SU2 history {path} lacks columns {missing}; the run must set "
                "HISTORY_OUTPUT RMS_RES and WRT_ZONE_HIST."
            )
        zone_cols.append(cols)
    resid = pooled_residuals(zone_cols, [z.n_point for z in zones])

    path = turbo_history_path(workdir)
    cols = _read_columns(path)
    turbo = _turbo_columns(cols, path, nz)
    n_log = min(len(resid), min(len(v) for v in turbo.values()))

    # Histories written before the plugin asked for wall times have none
    time = cols.get(_TIME_COLUMN, np.full(n_log, np.nan))

    out = ConvergenceHistory.from_grid(n_log, grid)
    fluid = grid.patches.outlet[0].block_view.fluid
    mdot_ref = fluid.rhoV_ref * grid[0].L_ref**2
    Nb = [z.Nb for z in zones]
    n_st = 2 * nz

    for i in range(n_log):
        mdot = np.full(n_st, np.nan)
        ho = np.full(n_st, np.nan)
        s = np.full(n_st, np.nan)
        for iz in range(nz):
            for k, side in enumerate(("In", "Out")):
                st = 2 * iz + k
                To = turbo[("TotTemperature", side, iz)][i]
                Po = turbo[("TotPressure", side, iz)][i]
                rho_nd, u_nd = fluid.set_P_T(Po / fluid.P_ref, To / fluid.T_ref)
                ho[st] = fluid.get_h(rho_nd, u_nd)
                s[st] = fluid.get_s(rho_nd, u_nd)
                # One passage's mass flow, scaled to the annulus.
                mdot[st] = abs(turbo[("MassFlow", side, iz)][i]) * Nb[iz] / mdot_ref

        conv = ConvergenceStep(
            residual=resid[i],
            mdot=mdot,
            ho=ho,
            s=s,
            mdot_target=np.nan,
            mdot_throttle=np.nan,
            dP_throttle=np.nan,
            dP_P=np.nan,
            dP_I=np.nan,
            dP_D=np.nan,
        )
        out.record_convergence(i, conv, time=time[i])

    return out
