"""Throwaway spike: a two-row duct with a mixing plane, run by SU2 multizone.

The periodic duct is split at mid i into two blocks joined by an ember mixing
plane; the downstream block may rotate. Each row of ``grid.rows`` becomes one
SU2 zone, run with SU2's turbomachinery machinery: Giles boundaries at the
inlet, outlet and both sides of the mixing plane.

SU2's turbo code takes the machine axis as z, so the mesh is written in SU2
coordinates (X, Y, Z) = (y, -z, x). Then SU2's angle atan2(Y, X) is ember's
theta = atan2(-z, y), so tangential velocity, flow angle and rotation keep
their ember signs. The map is a reflection, which the hexahedron handedness
check absorbs.

    uv run python spike/mixing/mixing_spike.py [Omega_dn] [Alpha_in_deg] [n_step]
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

import ember.grid
import ember.patch
from ember import util
from ember.cases import build_duct_grid
from ember.plugins.su2._mesh import _HEXA, _QUAD, _hexahedra, _quads

SU2 = Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD"


def to_su2(x, y, z):
    """ember Cartesian components to SU2's (X, Y, Z) = (y, -z, x)."""
    return y, -z, x


def from_su2(X, Y, Z):
    return Z, X, -Y


def build_grid(Omega_dn=0.0, Alpha_in=0.0):
    g = build_duct_grid(
        ncell=20000, cluster=False, nj=17, nk=13, periodic_k="full",
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0,
    )  # fmt: skip
    b = g[0]
    inlet, outlet = g.patches.inlet[0], g.patches.outlet[0]
    Po, To, P_out = float(inlet.Po.mean()), float(inlet.To.mean()), float(outlet.P.mean())

    im = b.shape[0] // 2
    up = b[: im + 1].copy(keep_patches=False)
    dn = b[im:].copy(keep_patches=False)
    up.patches["inlet"] = ember.patch.InletPatch(i=0)
    up.patches["mix"] = ember.patch.MixingPatch(i=-1)
    dn.patches["mix"] = ember.patch.MixingPatch(i=0)
    dn.patches["outlet"] = ember.patch.OutletPatch(i=-1)
    for blk in (up, dn):
        blk.patches.append(ember.patch.PeriodicPatch(k=0))
        blk.patches.append(ember.patch.PeriodicPatch(k=-1))
    dn.set_Omega(Omega_dn)

    grid = ember.grid.Grid([up, dn])
    grid.set_L_ref(0.1)
    i = grid.patches.inlet[0]
    i.set_Po_To(Po, To)
    i.set_Alpha(Alpha_in)
    i.set_Beta(0.0)
    grid.patches.outlet[0].set_P(P_out)
    return grid


def zones(grid):
    """One zone per row; the spike allows one block per row."""
    rows = grid.rows
    for r in rows:
        assert len(r) == 1, "spike: one block per row"
    return [r[0] for r in rows]


def zone_markers(block, iz):
    """{marker: face} for a duct block with whole-face patches."""
    m = {}
    for p in block.patches:
        lim = np.asarray(p.ijk_lim_abs)
        ax = int(p.const_dim)
        face = f"{'ijk'[ax]}{0 if lim[ax, 0] == 0 else 1}"
        if isinstance(p, ember.patch.MixingPatch):
            name = f"mix_in_{iz}" if face == "i0" else f"mix_out_{iz}"
        elif isinstance(p, ember.patch.InletPatch):
            name = "inlet"
        elif isinstance(p, ember.patch.OutletPatch):
            name = "outlet"
        elif isinstance(p, ember.patch.PeriodicPatch):
            name = f"per_{face}_{iz}"
        else:
            raise ValueError(type(p))
        m[name] = face
    m[f"wall_{iz}"] = ["j0", "j1"]
    return m


def write_mesh(blocks, path):
    with open(path, "w") as f:
        f.write(f"NZONE= {len(blocks)}\n")
        for iz, b in enumerate(blocks):
            shape = tuple(b.shape)
            X, Y, Z = to_su2(*(np.asarray(a, float) for a in (b.x, b.y, b.z)))
            idx = np.arange(np.prod(shape)).reshape(shape)
            hexes = _hexahedra(idx, X, Y, Z)
            f.write(f"IZONE= {iz + 1}\nNDIME= 3\nNELEM= {len(hexes)}\n")
            np.savetxt(f, np.column_stack([np.full(len(hexes), _HEXA), hexes, np.arange(len(hexes))]), fmt="%d")
            f.write(f"NPOIN= {idx.size}\n")
            np.savetxt(f, np.column_stack([X.ravel(), Y.ravel(), Z.ravel(), np.arange(idx.size)]), fmt="%.15e %.15e %.15e %d")
            mk = zone_markers(b, iz)
            f.write(f"NMARK= {len(mk)}\n")
            for name, face in mk.items():
                faces = face if isinstance(face, list) else [face]
                q = np.concatenate([_quads(idx, fc) for fc in faces])
                f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(q)}\n")
                np.savetxt(f, np.column_stack([np.full(len(q), _QUAD), q]), fmt="%d")


def write_restart(b, path):
    fl = lambda a: np.asarray(a, float).ravel()
    X, Y, Z = to_su2(fl(b.x), fl(b.y), fl(b.z))
    rho, P = fl(b.rho), fl(b.P)
    VX, VY, VZ = to_su2(fl(b.Vx), fl(b.Vy), fl(b.Vz))
    gamma = float(np.mean(b.cp) / np.mean(b.cv))
    E = P / (gamma - 1) + 0.5 * rho * (VX**2 + VY**2 + VZ**2)
    names = ["PointID", "x", "y", "z", "Density", "Momentum_x", "Momentum_y", "Momentum_z", "Energy"]
    cols = [np.arange(X.size), X, Y, Z, rho, rho * VX, rho * VY, rho * VZ, E]
    np.savetxt(path, np.column_stack(cols), delimiter=",", comments="",
               header=",".join(f'"{n}"' for n in names), fmt=["%d"] + ["%.15e"] * 8)  # fmt: skip


def read_restart(b, path):
    with open(path) as f:
        names = [n.strip().strip('"') for n in f.readline().split(",")]
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    c = {n: d[:, i] for i, n in enumerate(names)}
    xyz = np.column_stack(from_su2(c["x"], c["y"], c["z"]))
    bxyz = np.column_stack([np.asarray(a, float).ravel() for a in (b.x, b.y, b.z)])
    assert np.abs(xyz - bxyz).max() < 1e-6, "point order"
    rho = c["Density"]
    V = np.column_stack(from_su2(c["Momentum_x"], c["Momentum_y"], c["Momentum_z"])) / rho[:, None]
    gamma = float(np.mean(b.cp) / np.mean(b.cv))
    P = (gamma - 1) * (c["Energy"] - 0.5 * rho * np.sum(V * V, axis=1))
    _, Vxrt = util.cart_to_pol(bxyz, V, (0, 1, 2), (1, 1, 1))
    f = lambda a: np.asarray(a).reshape(b.shape).astype(np.float32)
    b.set_P_rho(f(P), f(rho))
    b.set_Vx(f(Vxrt[:, 0]))
    b.set_Vr(f(Vxrt[:, 1]))
    b.set_Vt(f(Vxrt[:, 2]))


def config(grid, blocks, n_step, cfl):
    b0 = blocks[0]
    inlet, outlet = grid.patches.inlet[0], grid.patches.outlet[0]
    Po, To = float(inlet.Po.mean()), float(inlet.To.mean())
    a = np.radians(float(np.mean(inlet.Alpha)))
    beta = np.radians(float(np.mean(inlet.Beta)))
    P_out = float(outlet.P.mean())
    gamma = float(np.mean(b0.cp) / np.mean(b0.cv))
    nz = len(blocks)

    per = []
    for iz, b in enumerate(blocks):
        pitch = 360.0 / float(np.mean(b.Nb))
        per.append(f"per_k0_{iz}, per_k1_{iz}, 0.0, 0.0, 0.0, 0.0, 0.0, {pitch}, 0.0, 0.0, 0.0")
    turbo = ["inlet"] + [m for iz in range(nz - 1) for m in (f"mix_out_{iz}", f"mix_in_{iz + 1}")] + ["outlet"]
    mix = turbo[1:-1]
    rf = "1.0, 0.0"  # Giles relaxation: average, Fourier
    giles = [f"inlet, TOTAL_CONDITIONS_PT, {Po}, {To}, {np.cos(a)}, {np.sin(a)}, {beta}, {rf}"]
    for m in mix:
        kind = "MIXING_OUT" if m.startswith("mix_out") else "MIXING_IN"
        giles.append(f"{m}, {kind}, 0.0, 0.0, 0.0, 0.0, 0.0, {rf}")
    giles.append(f"outlet, STATIC_PRESSURE_1D, {P_out}, 0.0, 0.0, 0.0, 0.0, {rf}")

    lines = [
        "SOLVER= EULER",
        "MATH_PROBLEM= DIRECT",
        "MULTIZONE= YES",
        f"CONFIG_LIST= ({', '.join(f'zone_{iz}.cfg' for iz in range(nz))})",
        "RESTART_SOL= YES",
        "READ_BINARY_RESTART= NO",
        f"MACH_NUMBER= {float(np.mean(b0.Ma))}",
        "AOA= 0.0",
        "INIT_OPTION= TD_CONDITIONS",
        "FREESTREAM_OPTION= TEMPERATURE_FS",
        f"FREESTREAM_PRESSURE= {float(np.mean(b0.P))}",
        f"FREESTREAM_TEMPERATURE= {float(np.mean(b0.T))}",
        "REF_DIMENSIONALIZATION= DIMENSIONAL",
        "FLUID_MODEL= IDEAL_GAS",
        f"GAMMA_VALUE= {gamma}",
        f"GAS_CONSTANT= {float(np.mean(b0.Rgas))}",
        "MESH_FILENAME= mesh.su2",
        "MESH_FORMAT= SU2",
        f"MARKER_EULER= ({', '.join(f'wall_{iz}' for iz in range(nz))})",
        f"MARKER_PERIODIC= ({', '.join(per)})",
        f"MARKER_TURBOMACHINERY= ({', '.join(turbo)})",
        f"MARKER_ZONE_INTERFACE= ({', '.join(mix)})",
        f"MARKER_MIXINGPLANE_INTERFACE= ({', '.join(mix)})",
        f"MARKER_GILES= ({', '.join(giles)})",
        "SPATIAL_FOURIER= NO",
        f"TURBOMACHINERY_KIND= {' '.join(['AXIAL'] * nz)}",
        f"TURBO_PERF_KIND= ({', '.join(['TURBINE'] * nz)})",
        "MIXINGPLANE_INTERFACE_KIND= LINEAR_INTERPOLATION",
        "AVERAGE_PROCESS_KIND= MIXEDOUT",
        "PERFORMANCE_AVERAGE_PROCESS_KIND= MIXEDOUT",
        "MIXEDOUT_COEFF= (1.0, 1.0E-05, 15)",
        "AVERAGE_MACH_LIMIT= 0.03",
        "MARKER_ANALYZE= (inlet, outlet)",
        "NUM_METHOD_GRAD= GREEN_GAUSS",
        f"CFL_NUMBER= {cfl}",
        "CFL_ADAPT= NO",
        f"OUTER_ITER= {n_step}",
        "LINEAR_SOLVER= FGMRES",
        "LINEAR_SOLVER_PREC= ILU",
        "LINEAR_SOLVER_ERROR= 1E-6",
        "LINEAR_SOLVER_ITER= 10",
        "CONV_NUM_METHOD_FLOW= ROE",
        "MUSCL_FLOW= YES",
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT",
        "SCREEN_OUTPUT= (OUTER_ITER, RMS_DENSITY[0], RMS_DENSITY[1], RMS_ENERGY[0], RMS_ENERGY[1])",
        "HISTORY_OUTPUT= (ITER, RMS_RES, TURBO_PERF)",
        "WRT_ZONE_HIST= YES",
        "OUTPUT_FILES= RESTART_ASCII",
        f"OUTPUT_WRT_FREQ= {n_step}",
        "CONV_FILENAME= history",
        "SOLUTION_FILENAME= solution_flow",
        "RESTART_FILENAME= restart_flow",
    ]
    zcfg = []
    for b in blocks:
        Om = float(np.mean(b.Omega))
        if Om == 0.0:
            zcfg.append("GRID_MOVEMENT= NONE\n")
        else:
            zcfg.append(
                "GRID_MOVEMENT= ROTATING_FRAME\nMOTION_ORIGIN= 0.0 0.0 0.0\n"
                f"ROTATION_RATE= 0.0 0.0 {Om}\n"
            )
    return "\n".join(lines) + "\n", zcfg


def report(grid, blocks, tag):
    print(f"--- {tag}")
    for iz, b in enumerate(blocks):
        for name, i in (("in ", 0), ("out", -1)):
            s = b[i]
            mdot = float(np.sum(np.asarray(b.rho)[i] * np.asarray(b.Vx)[i]))  # node sum, a proxy
            print(
                f"zone {iz} {name}: P {np.mean(s.P):9.1f}  Po {np.mean(s.Po):9.1f}  "
                f"To {np.mean(s.To):6.2f}  Vx {np.mean(s.Vx):6.2f}  Vt {np.mean(s.Vt):7.3f}  "
                f"Alpha {np.mean(s.Alpha):6.2f}  Alpha_rel {np.mean(s.Alpha_rel):6.2f}  rhoVx-sum {mdot:.4g}"
            )


def main(Omega_dn=0.0, Alpha_in=0.0, n_step=1000, cfl=5.0, nthread=4):
    grid = build_grid(float(Omega_dn), float(Alpha_in))
    blocks = zones(grid)
    d = Path(__file__).with_name(f"run_om{float(Omega_dn):g}_al{float(Alpha_in):g}")
    d.mkdir(exist_ok=True)
    write_mesh(blocks, d / "mesh.su2")
    for iz, b in enumerate(blocks):
        write_restart(b, d / f"solution_flow_{iz}.csv")
    master, zc = config(grid, blocks, int(n_step), float(cfl))
    (d / "run.cfg").write_text(master)
    for iz, t in enumerate(zc):
        (d / f"zone_{iz}.cfg").write_text(t)
    report(grid, blocks, "initial")
    with open(d / "log.txt", "w") as log:
        r = subprocess.run([str(SU2), "-t", str(nthread), "run.cfg"], cwd=d, stdout=log, stderr=subprocess.STDOUT)
    print("exit", r.returncode, "dir", d)
    if r.returncode:
        print("\n".join((d / "log.txt").read_text().splitlines()[-20:]))
        return
    for iz, b in enumerate(blocks):
        read_restart(b, d / f"restart_flow_{iz}.csv")
    report(grid, blocks, "final")


if __name__ == "__main__":
    main(*sys.argv[1:])
