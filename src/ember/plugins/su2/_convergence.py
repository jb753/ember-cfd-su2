"""Reconstruct an ember ConvergenceHistory from an SU2 ``history.csv``.

Same shape as the Turbostream parsers: the history is sized with
:meth:`~ember.convergence_history.ConvergenceHistory.from_grid` and filled a
step at a time through ``record_convergence``, the grid supplying the fluid and
reference scales that the dimensional history never records.

The run must ask SU2 for the surface fields, with ``MARKER_ANALYZE= (inlet,
outlet)`` and ``HISTORY_OUTPUT= ITER RMS_RES SURFACE_MASSFLOW
SURFACE_TOTAL_PRESSURE SURFACE_TOTAL_TEMPERATURE``; the per-marker columns
``Avg_Massflow(inlet)`` and so on are what is read here. The unsuffixed columns
are domain-wide and are ignored.
"""

import numpy as np

from ember.convergence_history import ConvergenceHistory
from ember.grid import ConvergenceStep

_RESIDUAL_COLUMNS = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]")


def _read_columns(filename):
    """Read ``history.csv`` into ``{stripped column name: float array}``."""
    with open(filename) as f:
        header = f.readline()
        names = [n.strip().strip('"').strip() for n in header.split(",")]
        rows = [line.split(",") for line in f if line.strip()]
    if not rows:
        raise ValueError(f"No completed iterations found in SU2 history {filename}")
    data = np.array(rows, dtype=float)
    if data.shape[1] != len(names):
        raise ValueError(f"SU2 history {filename} has ragged rows")
    return dict(zip(names, data.T))


def parse_su2_history(filename, grid):
    """Reconstruct a ConvergenceHistory from an SU2 ``history.csv``.

    Parameters
    ----------
    filename : str or Path
        Path to the history file.
    grid : ember.grid.Grid
        The grid that was solved, supplying the fluid and reference scales and
        the blade counts that convert the modelled passage's mass flow to the
        whole annulus.

    Raises
    ------
    ValueError
        If the file has no iterations, or lacks a column that is needed.
    """
    cols = _read_columns(filename)

    needed = list(_RESIDUAL_COLUMNS) + [
        f"Avg_{q}({m})"
        for m in ("inlet", "outlet")
        for q in ("Massflow", "TotalTemp", "TotalPress")
    ]
    missing = [c for c in needed if c not in cols]
    if missing:
        raise ValueError(
            f"SU2 history {filename} lacks columns {missing}; the run must set "
            "MARKER_ANALYZE and the SURFACE_* history fields."
        )

    n_log = len(cols["rms[Rho]"])
    out = ConvergenceHistory.from_grid(n_log, grid)

    inlet_patch = grid.patches.inlet[0]
    outlet_patch = grid.patches.outlet[0]
    fluid = outlet_patch.block_view.fluid
    Nb = {
        "inlet": float(np.mean(inlet_patch.block.Nb)),
        "outlet": float(np.mean(outlet_patch.block.Nb)),
    }

    n_row = len(grid.rows)
    n_st = 2 * n_row
    station = {"inlet": 0, "outlet": n_st - 1}
    mdot_ref = fluid.rhoV_ref * grid[0].L_ref**2

    # SU2 logs rms residuals as log10; ember holds them linear. All five
    # components are present, unlike TS4's single density-flux residual.
    resid = np.column_stack([10.0 ** cols[c] for c in _RESIDUAL_COLUMNS])

    for i in range(n_log):
        mdot = np.full(n_st, np.nan)
        ho = np.full(n_st, np.nan)
        s = np.full(n_st, np.nan)
        for m in ("inlet", "outlet"):
            st = station[m]
            To = cols[f"Avg_TotalTemp({m})"][i]
            Po = cols[f"Avg_TotalPress({m})"][i]
            rho_nd, u_nd = fluid.set_P_T(Po / fluid.P_ref, To / fluid.T_ref)
            ho[st] = fluid.get_h(rho_nd, u_nd)
            s[st] = fluid.get_s(rho_nd, u_nd)
            # SU2 reports flow out of the domain as negative.
            mdot[st] = abs(cols[f"Avg_Massflow({m})"][i]) * Nb[m] / mdot_ref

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
        # history.csv carries no wall time, so none is recorded.
        out.record_convergence(i, conv, time=np.nan)

    return out
