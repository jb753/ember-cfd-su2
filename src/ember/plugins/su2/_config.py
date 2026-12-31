"""Write the SU2 configuration files for a grid and a solver.

Every run uses SU2's multizone turbomachinery path, one zone per row of the
grid (see :mod:`ember.plugins.su2._mesh`), even a single row. The master file
holds the markers and numerics; each zone file holds only that zone's frame
motion. Giles boundary conditions are used at the inlet, the outlet and both
sides of each mixing plane.

Everything that follows from the grid (boundary conditions, fluid, initial
state, rotation) is taken from it here, not from the solver, so one
``SU2Solver`` can be used for many grids. Cases the writer cannot express are
refused rather than approximated:

* the outlet static pressure must be uniform along the span, or follow from
  radial equilibrium. A uniform one is imposed at each spanwise section, as
  ember imposes a scalar outlet pressure at each span station.

A uniform inlet is a Giles boundary. The Giles inlet takes one stagnation
state and one flow direction for the whole boundary, so an inlet that varies
along the span is instead an ordinary ``MARKER_INLET`` reading a profile file
(see ``_inlet``), which is not non-reflecting.

An outlet with ember's radial equilibrium adjustment
(:meth:`~ember.patch.OutletPatch.set_adjustment`) is a Giles
``RADIAL_EQUILIBRIUM`` boundary. Both codes integrate ``dp/dr = rho Vt^2 / r``
from the current flow, but THE PRESSURE GIVEN TO ``set_P`` IS HELD IN DIFFERENT
PLACES: at the hub in ember, at the middle spanwise section, ``nspan // 2``, in
SU2. It is passed on as it is, since the difference depends on the swirl in the
solution, which is not known before the run. ember's relaxation factor ``rf``
has no counterpart: SU2 applies the profile unrelaxed.

The flow direction is given in SU2's turbomachinery frame (axial, tangential,
radial). With the mesh written as described in ``_mesh``, SU2's tangential
direction is ember's ``+theta``, so ember's yaw angle ``Alpha`` passes through
with its sign. SU2 reads the first two components as a direction,
``alpha = atan(F1 / F0)``, and the third directly as the pitch angle in
radians.
"""

import numpy as np

from ember.plugins.su2._inlet import INLET_NAME, inlet_is_profiled
from ember.plugins.su2._mesh import turbo_markers
from ember.plugins.su2._zone import grid_zones

MESH_NAME = "mesh.su2"
CFG_NAME = "run.cfg"  # SU2 names the multizone history after it: run.csv
HISTORY_NAME = "history"  # each zone's history, history_<z>.csv
RESTART_NAME = "restart_flow"  # SU2 writes restart_flow_<z>.csv
START_NAME = "solution_flow"  # and starts from solution_flow_<z>.csv


def zone_cfg_name(iz):
    return f"zone_{iz}.cfg"


def _mean(a):
    return float(np.mean(a))


def _uniform(a, what, rtol=1e-6):
    """The single value of a patch quantity that must not vary; refuse if it does."""
    a = np.asarray(a, dtype=float)
    v = float(np.mean(a))
    if np.ptp(a) > rtol * max(abs(v), 1.0):
        raise NotImplementedError(
            f"The {what} varies along the span ({a.min():.6g} to {a.max():.6g}); "
            "SU2's Giles boundary takes a single value"
        )
    return v


def _giles(name, kind, v1=0.0, v2=0.0, d=(0.0, 0.0, 0.0), relax=(1.0, 0.0)):
    """One MARKER_GILES entry: values, flow direction, relaxation factors.

    The two relaxation factors are for the boundary's pitchwise average and
    its Fourier modes; the latter is unused with SPATIAL_FOURIER off.
    """
    vals = [v1, v2, *d, *relax]
    return ", ".join([name, kind] + [repr(float(v)) for v in vals])


def _outlet_giles(outlet):
    """The outlet's MARKER_GILES entry: static pressure, or radial equilibrium."""
    if outlet._adjustment.get("radial_equilibrium", False):
        # The level given to set_P, as outlet.P may carry ember's own profile.
        # ember holds it at the hub and SU2 at mid-span; see the module docstring.
        return _giles("outlet", "RADIAL_EQUILIBRIUM", _mean(outlet.P_throttle))
    return _giles("outlet", "STATIC_PRESSURE", _uniform(outlet.P, "outlet static pressure"))


def config_texts(grid, solver, mesh_name=MESH_NAME, zones=None):
    """Return the text of the master config and of each zone's config."""
    zones = grid_zones(grid) if zones is None else zones
    nz = len(zones)
    turbo = turbo_markers(zones)
    inlet = grid.patches.inlet[0]
    outlet = grid.patches.outlet[0]

    b0 = inlet.block
    gamma = _mean(b0.cp) / _mean(b0.cv)
    Rgas = _mean(b0.Rgas)

    profiled = inlet_is_profiled(grid)
    Po, To = _mean(inlet.Po), _mean(inlet.To)
    alpha, beta = np.radians(_mean(inlet.Alpha)), np.radians(_mean(inlet.Beta))

    # The initial field, and the non-dimensionalisation reference.
    P0, T0, Ma0 = _mean(b0.P), _mean(b0.T), _mean(b0.Ma)

    walls = [n for z in zones for n in z.wall_markers]
    shrouds = [n for n in walls if n.startswith("shroud_")]
    viscous = not solver.inviscid

    # Pair z of MARKER_PERIODIC must belong to zone z: SU2 finds a zone's
    # spanwise sections from the periodic pair numbered after it.
    periodic = []
    for zone in zones:
        # The second marker is the first turned about the machine axis, in
        # ember's theta sense; in SU2's frame theta is the angle about +Z, so
        # the turn is about +Z with the same sign, in DEGREES.
        periodic.append(
            f"periodic_lo_{zone.iz}, periodic_hi_{zone.iz}, 0.0, 0.0, 0.0, "
            f"0.0, 0.0, {float(np.degrees(zone.pitch))!r}, 0.0, 0.0, 0.0"
        )

    giles = []
    if not profiled:
        giles.append(
            _giles(
                "inlet", "TOTAL_CONDITIONS_PT", Po, To, (np.cos(alpha), np.sin(alpha), beta)
            )
        )
    mixing = []
    for iz in range(nz - 1):
        up, dn = turbo[iz][1], turbo[iz + 1][0]
        mixing += [up, dn]
        giles += [_giles(up, "MIXING_OUT"), _giles(dn, "MIXING_IN")]
    giles.append(_outlet_giles(outlet))

    lines = [
        "% Written by ember-cfd-su2",
        f"SOLVER= {'RANS' if viscous else 'EULER'}",
    ]
    if viscous:
        lines.append("KIND_TURB_MODEL= SA")
    lines += [
        "MATH_PROBLEM= DIRECT",
        "MULTIZONE= YES",
        f"CONFIG_LIST= ({', '.join(zone_cfg_name(iz) for iz in range(nz))})",
        # Always start from the grid's own state, written as restart files.
        "RESTART_SOL= YES",
        "READ_BINARY_RESTART= NO",
        "",
        f"MACH_NUMBER= {Ma0!r}",
        "AOA= 0.0",
        "SIDESLIP_ANGLE= 0.0",
        "INIT_OPTION= TD_CONDITIONS",
        "FREESTREAM_OPTION= TEMPERATURE_FS",
        f"FREESTREAM_PRESSURE= {P0!r}",
        f"FREESTREAM_TEMPERATURE= {T0!r}",
        "REF_DIMENSIONALIZATION= DIMENSIONAL",
        "",
        "FLUID_MODEL= IDEAL_GAS",
        f"GAMMA_VALUE= {gamma!r}",
        f"GAS_CONSTANT= {Rgas!r}",
    ]
    if viscous:
        lines += [
            "VISCOSITY_MODEL= CONSTANT_VISCOSITY",
            f"MU_CONSTANT= {_mean(b0.mu)!r}",
            "CONDUCTIVITY_MODEL= CONSTANT_PRANDTL",
            f"PRANDTL_LAM= {_mean(b0.Pr)!r}",
            "PRANDTL_TURB= 0.9",
        ]
    lines += [
        "",
        f"MESH_FILENAME= {mesh_name}",
        "MESH_FORMAT= SU2",
        "",
    ]
    if walls:
        if viscous:
            lines.append(
                f"MARKER_HEATFLUX= ({', '.join(f'{w}, 0.0' for w in walls)})"
            )
            if solver.wall_function:
                lines.append(
                    "MARKER_WALL_FUNCTIONS= ("
                    + ", ".join(f"{w}, STANDARD_WALL_FUNCTION" for w in walls)
                    + ")"
                )
                # Under a passing blade tip SU2's first guess of the friction
                # velocity is far too low, and its solve needs more than the
                # default of 200 iterations to get there.
                lines.append("WALLMODEL_MAXITER= 1000")
        else:
            lines.append(f"MARKER_EULER= ({', '.join(walls)})")
    if shrouds:
        # Stationary walls of the rotating zones: no grid velocity on them.
        lines.append(f"MARKER_SHROUD= ({', '.join(shrouds)})")
    if profiled:
        # The values here are SU2's defaults for nodes the file does not
        # cover; it covers all of them.
        lines += [
            f"MARKER_INLET= (inlet, {To!r}, {Po!r}, 0.0, 0.0, 1.0)",
            "INLET_TYPE= TOTAL_CONDITIONS",
            "SPECIFIED_INLET_PROFILE= YES",
            f"INLET_FILENAME= {INLET_NAME}",
        ]
    lines += [
        f"MARKER_PERIODIC= ({', '.join(periodic)})",
        f"MARKER_TURBOMACHINERY= ({', '.join(m for pair in turbo for m in pair)})",
    ]
    if mixing:
        lines += [
            f"MARKER_ZONE_INTERFACE= ({', '.join(mixing)})",
            f"MARKER_MIXINGPLANE_INTERFACE= ({', '.join(mixing)})",
            "MIXINGPLANE_INTERFACE_KIND= LINEAR_INTERPOLATION",
        ]
        if viscous:
            lines.append("TURBULENT_MIXINGPLANE= YES")
    lines += [
        f"MARKER_GILES= ({', '.join(giles)})",
        "SPATIAL_FOURIER= NO",
        f"TURBOMACHINERY_KIND= {' '.join(['AXIAL'] * nz)}",
        # Only labels the performance output; no effect on the solution.
        f"TURBO_PERF_KIND= ({', '.join(['TURBINE'] * nz)})",
        "AVERAGE_PROCESS_KIND= MIXEDOUT",
        "PERFORMANCE_AVERAGE_PROCESS_KIND= MIXEDOUT",
        "MIXEDOUT_COEFF= (1.0, 1.0E-05, 15)",
        "AVERAGE_MACH_LIMIT= 0.03",
        "",
        # As SU2's turbomachinery test cases; also used for the MUSCL gradients.
        "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES",
        f"CFL_NUMBER= {solver.cfl!r}",
        "CFL_ADAPT= NO",
        f"OUTER_ITER= {solver.n_step}",
        "LINEAR_SOLVER= FGMRES",
        "LINEAR_SOLVER_PREC= ILU",
        "LINEAR_SOLVER_ERROR= 1E-6",
        "LINEAR_SOLVER_ITER= 10",
        "CONV_NUM_METHOD_FLOW= ROE",
        "MUSCL_FLOW= YES",
        f"SLOPE_LIMITER_FLOW= {'VENKATAKRISHNAN' if solver.limiter else 'NONE'}",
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
        "SCREEN_OUTPUT= (OUTER_ITER, "
        + ", ".join(f"RMS_DENSITY[{iz}], RMS_ENERGY[{iz}]" for iz in range(nz))
        + ")",
        # Residuals go to each zone's history_<z>.csv; the mixed-out state
        # at every zone's inflow and outflow goes to run.csv, as the group
        # TURBO_PERF[<last zone>]. SU2 renames a bare TURBO_PERF to that for
        # more than one zone but not for one, where it then matches nothing.
        # WALL_TIME in run.csv is the time since the march began.
        f"HISTORY_OUTPUT= (ITER, WALL_TIME, RMS_RES, TURBO_PERF[{nz - 1}])",
        "WRT_ZONE_HIST= YES",
        "OUTPUT_FILES= RESTART_ASCII",
        f"OUTPUT_WRT_FREQ= {max(solver.n_step, 1)}",
        f"CONV_FILENAME= {HISTORY_NAME}",
        f"SOLUTION_FILENAME= {START_NAME}",
        f"RESTART_FILENAME= {RESTART_NAME}",
        "",
    ]

    texts = []
    for zone in zones:
        Omega = zone.Omega
        if Omega == 0.0:
            texts.append("GRID_MOVEMENT= NONE\n")
        else:
            # Rotation about SU2's +Z, ember's +theta direction: ember's Omega
            # passes through with its sign (checked against SU2's grid velocity).
            texts.append(
                "GRID_MOVEMENT= ROTATING_FRAME\n"
                "MOTION_ORIGIN= 0.0 0.0 0.0\n"
                f"ROTATION_RATE= 0.0 0.0 {Omega!r}\n"
            )
    return "\n".join(lines), texts


def write_config(grid, solver, workdir, mesh_name=MESH_NAME, zones=None):
    """Write the master and zone configs into ``workdir``; return the master's path."""
    master, texts = config_texts(grid, solver, mesh_name, zones)
    for iz, text in enumerate(texts):
        (workdir / zone_cfg_name(iz)).write_text(text)
    path = workdir / CFG_NAME
    path.write_text(master)
    return path
