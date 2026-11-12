"""Write the SU2 configuration file for a grid and a solver.

Everything that follows from the grid (boundary conditions, fluid, initial
state) is taken from it here, not from the solver, so one ``SU2Solver`` can be
used for many grids. Cases the writer cannot yet express are refused.
"""

import numpy as np

from ember.plugins.su2._mesh import marker_faces

MESH_NAME = "mesh.su2"
CFG_NAME = "run.cfg"
RESTART_NAME = "restart_flow.csv"  # SU2 writes the solution here
START_NAME = "solution_flow.csv"  # and starts from this, written from the grid
from ember.plugins.su2._inlet import INLET_NAME  # noqa: E402
HISTORY_NAME = "history"  # SU2 appends .csv


def _mean(a):
    return float(np.mean(a))


def config_text(grid, solver, mesh_name=MESH_NAME):
    """Return the text of the SU2 config for ``grid`` run with ``solver``."""
    if len(grid) != 1:
        raise NotImplementedError("one block only")
    block = grid[0]
    inlet = grid.patches.inlet[0]
    outlet = grid.patches.outlet[0]

    if _mean(np.abs(block.Omega)) != 0.0:
        raise NotImplementedError("rotating blocks are not supported yet")

    gamma = _mean(block.cp) / _mean(block.cv)
    Rgas = _mean(block.Rgas)
    Po, To = _mean(inlet.Po), _mean(inlet.To)
    P_out = _mean(outlet.P)

    # The initial field, and the non-dimensionalisation reference.
    P0, T0, Ma0 = _mean(block.P), _mean(block.T), _mean(block.Ma)

    markers = marker_faces(block)
    viscous = not solver.inviscid
    lines = [
        "% Written by ember-cfd-su2",
        f"SOLVER= {'RANS' if viscous else 'EULER'}",
    ]
    if viscous:
        lines.append("KIND_TURB_MODEL= SA")
    lines += [
        "MATH_PROBLEM= DIRECT",
        # Always start from the grid's own state, written as a restart file.
        "RESTART_SOL= YES",
        "READ_BINARY_RESTART= NO",
        "",
        f"MACH_NUMBER= {Ma0}",
        "AOA= 0.0",
        "SIDESLIP_ANGLE= 0.0",
        "INIT_OPTION= TD_CONDITIONS",
        "FREESTREAM_OPTION= TEMPERATURE_FS",
        f"FREESTREAM_PRESSURE= {P0}",
        f"FREESTREAM_TEMPERATURE= {T0}",
        "REF_DIMENSIONALIZATION= DIMENSIONAL",
        "",
        "FLUID_MODEL= IDEAL_GAS",
        f"GAMMA_VALUE= {gamma}",
        f"GAS_CONSTANT= {Rgas}",
    ]
    if viscous:
        lines += [
            "VISCOSITY_MODEL= CONSTANT_VISCOSITY",
            f"MU_CONSTANT= {_mean(block.mu)}",
            "CONDUCTIVITY_MODEL= CONSTANT_PRANDTL",
            f"PRANDTL_LAM= {_mean(block.Pr)}",
            "PRANDTL_TURB= 0.9",
            "FREESTREAM_TURBULENCEINTENSITY= 0.05",
            "FREESTREAM_TURB2LAMVISCRATIO= 10.0",
        ]
    lines += [
        "",
        f"MESH_FILENAME= {mesh_name}",
        "MESH_FORMAT= SU2",
        "",
    ]
    if "wall" in markers:
        if viscous:
            lines.append("MARKER_HEATFLUX= ( wall, 0.0 )")
            if solver.wall_function:
                lines.append("MARKER_WALL_FUNCTIONS= ( wall, STANDARD_WALL_FUNCTION )")
        else:
            lines.append("MARKER_EULER= ( wall )")
    if "periodic_k0" in markers:
        # The k faces are one pitch apart in theta. SU2 wants the rotation
        # about the x axis from the first marker to the second, in DEGREES
        # (radians diverge, by experiment). With ember's theta = atan2(-z, y) a
        # right-handed rotation by phi about +x takes theta to theta - phi, and
        # k0 to k1 raises theta by one pitch, so phi is minus the pitch.
        pitch_deg = 360.0 / _mean(block.Nb)
        lines.append(
            "MARKER_PERIODIC= ( periodic_k0, periodic_k1, 0.0, 0.0, 0.0, "
            f"{-pitch_deg}, 0.0, 0.0, 0.0, 0.0, 0.0 )"
        )
    lines += [
        "INLET_TYPE= TOTAL_CONDITIONS",
        # The values here are placeholders: the profile file sets the state and
        # the direction at every inlet node (see _inlet.py).
        f"MARKER_INLET= ( inlet, {To}, {Po}, 1.0, 0.0, 0.0 )",
        "SPECIFIED_INLET_PROFILE= YES",
        f"INLET_FILENAME= {INLET_NAME}",
        f"MARKER_OUTLET= ( outlet, {P_out} )",
        # Per-boundary mass flow and stagnation state, read by the parser.
        "MARKER_ANALYZE= ( inlet, outlet )",
        "",
        "NUM_METHOD_GRAD= GREEN_GAUSS",
        f"CFL_NUMBER= {solver.cfl}",
        "CFL_ADAPT= NO",
        f"ITER= {solver.n_step}",
        "LINEAR_SOLVER= FGMRES",
        "LINEAR_SOLVER_PREC= ILU",
        "LINEAR_SOLVER_ERROR= 1E-6",
        "LINEAR_SOLVER_ITER= 10",
        "CONV_NUM_METHOD_FLOW= ROE",
        "MUSCL_FLOW= YES",
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT",
    ]
    if viscous:
        lines += [
            "CONV_NUM_METHOD_TURB= SCALAR_UPWIND",
            "MUSCL_TURB= NO",
            "TIME_DISCRE_TURB= EULER_IMPLICIT",
        ]
    lines += [
        "",
        "SCREEN_OUTPUT= INNER_ITER RMS_DENSITY RMS_ENERGY",
        "HISTORY_OUTPUT= ITER RMS_RES SURFACE_MASSFLOW SURFACE_TOTAL_PRESSURE SURFACE_TOTAL_TEMPERATURE",
        "OUTPUT_FILES= RESTART_ASCII",
        f"OUTPUT_WRT_FREQ= {max(solver.n_step, 1)}",
        f"CONV_FILENAME= {HISTORY_NAME}",
        "SOLUTION_FILENAME= solution_flow",
        "RESTART_FILENAME= restart_flow",
        "",
    ]
    return "\n".join(lines)


def write_config(grid, solver, workdir, mesh_name=MESH_NAME):
    """Write the config into ``workdir``; return its path."""
    path = workdir / CFG_NAME
    path.write_text(config_text(grid, solver, mesh_name))
    return path
