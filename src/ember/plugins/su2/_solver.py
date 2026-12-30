"""Run SU2 as a subprocess through ember's uniform solver interface."""

import logging
import os
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from ember.convergence_history import ConvergenceHistory
from ember.grid import DivergenceError
from ember.solver import BaseSolver

from ember.plugins.su2._config import (
    MESH_NAME,
    RESTART_NAME,
    START_NAME,
    write_config,
)
from ember.plugins.su2._convergence import (
    parse_su2_history,
    turbo_history_path,
    zone_history_path,
)
from ember.plugins.su2._log import archive_log
from ember.plugins.su2._inlet import inlet_is_profiled, inlet_path, write_inlet_profile
from ember.plugins.su2._mesh import write_su2_mesh
from ember.plugins.su2._results import read_solution, write_restart, zone_path
from ember.plugins.su2._zone import grid_zones

logger = logging.getLogger("ember")

LOG_NAME = "log.txt"

# What SU2 prints before it exits 1 on a blow-up. Exit code 1 alone is not
# enough: configuration and mesh errors leave the same code.
_DIVERGED_TEXT = "has diverged"

# SU2 pairs the nodes of two periodic markers by rotating one onto the other,
# to an absolute tolerance in mesh units. When a node finds no partner it
# prints per-node "Bad match" lines and then this, and carries on, exiting 0:
# the periodic coupling is then to the wrong nodes and the answer is wrong.
_BAD_MATCH_TEXT = "Bad matches found"
_re_donor_distance = re.compile(
    r"Nearest donor distance:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)"
)


@dataclass(frozen=True)
class SU2Solver(BaseSolver):
    """Configuration for running SU2 on an ember grid.

    Parameters
    ----------
    executable : str
        The SU2_CFD command, on ``PATH`` or a full path.
    n_threads : int
        OpenMP threads, if SU2 was built with OpenMP; otherwise ignored by it.
    cfl : float
        CFL number of the implicit march.
    n_step : int
        Number of iterations.
    inviscid : bool
        Euler equations, with walls as slip walls.
    wall_function : bool
        Standard wall function on the walls of a viscous run.
    limiter : bool
        Venkatakrishnan slope limiter on the flow reconstruction. Off by
        default: on smooth subsonic flow it stalls convergence and thickens
        the boundary layers. Turn it on for flows with shocks.
    """

    executable: str = "SU2_CFD"
    n_threads: int = 1
    cfl: float = 20.0
    n_step: int = 1000
    inviscid: bool = False
    wall_function: bool = True
    limiter: bool = False

    def soft(self, n_step=None):
        """A copy with a lower CFL, trading speed for robustness.

        Parameters
        ----------
        n_step : int, optional
            Length of the soft march. Defaults to this solver's own.
        """
        n_step = self.n_step if n_step is None else n_step
        return replace(self, n_step=n_step, cfl=min(self.cfl, 1.0))

    def run(self, grid, workdir=None):
        """Write, run, and read SU2 for ``grid`` in ``workdir``, in place.

        Advances ``grid`` with the solved flow field and returns the
        convergence history. The run starts from the grid's own flow state,
        passed to SU2 as a restart file, so any initial guess set on the ember
        side is the one SU2 marches from.

        If the solver diverged nothing is raised: the history comes back with
        ``diverged`` set and ``grid`` is left as it was.

        Raises
        ------
        RuntimeError
            If SU2 failed for another reason, or left no readable history.
        """
        if workdir is None:
            raise ValueError("SU2Solver.run() needs a workdir to run in.")
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)

        # Keep the previous run's log, and clear its results so a failed run
        # cannot be mistaken for them.
        archive_log(workdir, LOG_NAME)
        zones = grid_zones(grid)
        stale = [turbo_history_path(workdir)]
        for iz in range(len(zones)):
            stale += [zone_path(workdir, RESTART_NAME, iz), zone_history_path(workdir, iz)]
        stale.append(inlet_path(workdir, grid))
        for path in stale:
            path.unlink(missing_ok=True)
        log_path = workdir / LOG_NAME

        write_su2_mesh(grid, workdir / MESH_NAME, zones)
        write_restart(grid, workdir, START_NAME, viscous=not self.inviscid, zones=zones)
        if inlet_is_profiled(grid):
            write_inlet_profile(grid, workdir, viscous=not self.inviscid, zones=zones)
        cfg = write_config(grid, self, workdir, zones=zones)

        env = dict(os.environ, OMP_NUM_THREADS=str(self.n_threads))
        with open(log_path, "w") as log:
            proc = subprocess.run(
                [self.executable, "-t", str(self.n_threads), cfg.name],
                cwd=workdir,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )

        text = log_path.read_text(errors="replace")

        # Checked first, whatever the exit code: a run that diverged from a
        # wrong periodic coupling failed for this reason, not a flow one.
        if _BAD_MATCH_TEXT in text:
            dist = [float(d) for d in _re_donor_distance.findall(text)]
            far = f"; the worst node is {max(dist):.3g} from its partner" if dist else ""
            raise RuntimeError(
                "SU2 could not match the nodes of a pair of periodic markers "
                f"periodic_lo_<z>, periodic_hi_<z> (see {log_path}){far}. Its "
                "tolerance is an absolute 1e-6 in mesh units, so a periodic "
                "grid can fail it by float32 rounding at large radius, or "
                "because the rotation angle is wrong."
            )

        if proc.returncode != 0:
            if _DIVERGED_TEXT in text:
                logger.error("Solver diverged: see %s", log_path)
                return _diverged_history(workdir, grid, zones)
            tail = "\n".join(text.splitlines()[-15:])
            raise RuntimeError(
                f"SU2 exited with code {proc.returncode}; end of {log_path}:\n{tail}"
            )

        try:
            read_solution(grid, workdir, RESTART_NAME, zones)
        except DivergenceError as err:
            logger.error("Solver diverged: %s", err)
            return _diverged_history(workdir, grid, zones)

        try:
            return parse_su2_history(workdir, grid, zones)
        except Exception as e:
            raise RuntimeError(
                f"SU2 left no readable convergence history in {workdir}: {e}"
            ) from e


def _diverged_history(workdir, grid, zones):
    """The history of a run that diverged, marked as such.

    The history up to the blow-up where it parses, otherwise an empty one.
    """
    try:
        history = parse_su2_history(workdir, grid, zones)
    except Exception as e:
        logger.warning("No readable history from the diverged run: %s", e)
        history = ConvergenceHistory.from_grid(1, grid)
    history.diverged = True
    return history
