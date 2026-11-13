"""Throwaway: can a turbo zone's inflow be a MARKER_INLET with a profile file?

Writes the two-row case with the plugin (uniform inlet), then edits run.cfg to
swap the Giles inlet for MARKER_INLET + SPECIFIED_INLET_PROFILE, writes a
spanwise yaw profile (Alpha 0 at hub to 20 deg at casing) and runs SU2.

    uv run python spike/mixing/inlet_profile_spike.py [n_step]
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from ember.plugins.su2 import SU2Solver
from ember.plugins.su2._config import write_config
from ember.plugins.su2._mesh import to_su2, write_su2_mesh
from ember.plugins.su2._results import read_solution, write_restart

sys.path.insert(0, str(Path(__file__).parent))
from mixing_spike import build_grid  # noqa: E402

EXE = str(Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD")


def inlet_rows(block, Po, To, alpha_j):
    """One row per i=0 node, in SU2 axes, direction from the polar angles."""
    x, y, z = (np.asarray(a, dtype=float)[0] for a in (block.x, block.y, block.z))
    al = np.broadcast_to(np.radians(alpha_j)[:, None], x.shape)
    theta = np.arctan2(-z, y)  # ember's polar angle
    # Polar unit direction (x, r, t) with Beta = 0, to ember Cartesian.
    nx, nr, nt = np.cos(al), 0.0 * al, np.sin(al)
    c, s = np.cos(theta), np.sin(theta)
    ny, nz = c * nr - s * nt, -s * nr - c * nt
    X, Y, Z = to_su2(x.ravel(), y.ravel(), z.ravel())
    NX, NY, NZ = to_su2(nx.ravel(), ny.ravel(), nz.ravel())
    n = X.size
    return np.column_stack([X, Y, Z, np.full(n, To), np.full(n, Po), NX, NY, NZ])


def main(n_step=600, giles=False):
    n_step = int(n_step)
    wd = Path(__file__).parent / ("run_profile_giles" if giles else "run_profile")
    wd.mkdir(exist_ok=True)
    for f in wd.glob("*"):
        f.unlink()

    g = build_grid(Omega_dn=100.0, Alpha_in=0.0)
    b0 = g[0]
    nj = b0.shape[1]
    alpha_j = np.linspace(0.0, 20.0, nj)
    inlet = g.patches.inlet[0]
    Po, To = float(np.mean(inlet.Po)), float(np.mean(inlet.To))

    solver = SU2Solver(executable=EXE, inviscid=True, n_step=n_step, n_threads=4)
    write_su2_mesh(g, wd / "mesh.su2")
    cfg = write_config(g, solver, wd)
    write_restart(g, wd, "solution_flow")

    rows = inlet_rows(b0, Po, To, alpha_j)
    names = ["COORD-X", "COORD-Y", "COORD-Z", "TOTAL_TEMPERATURE", "TOTAL_PRESSURE",
             "NORMAL-X", "NORMAL-Y", "NORMAL-Z"]  # fmt: skip
    with open(wd / "inlet_0.dat", "w") as f:
        f.write(f"NMARK= 1\nMARKER_TAG= inlet\nNROW= {len(rows)}\nNCOL= {len(names)}\n")
        f.write("# " + "\t".join(names) + "\n")
        np.savetxt(f, rows, delimiter="\t", fmt="%.15e")

    text = cfg.read_text()
    if not giles:
        # Drop the Giles inlet entry, add a profile inlet.
        text = re.sub(r"MARKER_GILES= \(inlet, TOTAL_CONDITIONS_PT(, [^,]+){7}, ", "MARKER_GILES= (", text)
        text += (
            f"MARKER_INLET= (inlet, {To!r}, {Po!r}, 0.0, 0.0, 1.0)\n"
            "INLET_TYPE= TOTAL_CONDITIONS\n"
            "SPECIFIED_INLET_PROFILE= YES\n"
            "INLET_FILENAME= inlet.dat\n"
        )
    cfg.write_text(text)
    print([l for l in text.splitlines() if "INLET" in l or "GILES" in l])

    env = dict(os.environ, OMP_NUM_THREADS="4")
    with open(wd / "log.txt", "w") as log:
        p = subprocess.run([EXE, "-t", "4", cfg.name], cwd=wd, env=env, stdout=log,
                           stderr=subprocess.STDOUT)  # fmt: skip
    print("exit", p.returncode)
    print(subprocess.run(["tail", "-5", str(wd / "log.txt")], capture_output=True, text=True).stdout)
    if p.returncode:
        return
    read_solution(g, wd, "restart_flow")

    for iz, b in enumerate(g):
        for name, i in (("in ", 0), ("out", -1)):
            s = b[i]
            # pitch mean per span station
            al = np.mean(np.asarray(s.Alpha, dtype=float), axis=-1).ravel()
            po = np.mean(np.asarray(s.Po, dtype=float), axis=-1).ravel()
            p_ = np.mean(np.asarray(s.P, dtype=float), axis=-1).ravel()
            print(f"zone {iz} {name} Alpha by span: {np.round(al, 2)}")
            print(f"           Po by span:    {np.round(po, 0)}")
            print(f"           P by span:     {np.round(p_, 0)}")
    print("target Alpha:", np.round(alpha_j, 2))
    h = subprocess.run(["tail", "-2", str(wd / "history_0.csv")], capture_output=True, text=True).stdout
    print("zone 0 history tail:", h)
    h = subprocess.run(["tail", "-1", str(wd / "history_1.csv")], capture_output=True, text=True).stdout
    print("zone 1 history tail:", h)


if __name__ == "__main__":
    main(*sys.argv[1:2], giles=len(sys.argv) > 2)
