"""Throwaway: is the rotating zone's energy residual stall real?

Runs a case, then runs it on again from where it stopped, and reports where
the flow changed between the two.

    uv run python spike/mixing/rotating_debug.py case n_step
    case: one_rot (one row, Omega=100), one_still, two_rot
"""

import sys
from pathlib import Path

import numpy as np

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver

sys.path.insert(0, str(Path(__file__).parent))
from mixing_spike import build_grid  # noqa: E402

EXE = str(Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD")
KEYS = ("rho", "P", "Vx", "Vr", "Vt", "To", "Po")


def one_row(Omega):
    g = build_duct_grid(
        ncell=20000, cluster=False, nj=17, nk=13, periodic_k="full",
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0,
    )  # fmt: skip
    g[0].set_Omega(Omega)
    return g


def snap(g):
    return [{k: np.array(getattr(b, k), dtype=float) for k in KEYS} for b in g]


def main(case="one_rot", n_step=600):
    n_step = int(n_step)
    g = {"one_rot": lambda: one_row(100.0), "one_still": lambda: one_row(0.0),
         "two_rot": lambda: build_grid(Omega_dn=100.0)}[case]()  # fmt: skip
    s = SU2Solver(executable=EXE, inviscid=True, n_step=n_step, n_threads=4)
    wd = Path(__file__).parent / f"debug_{case}"
    h1 = s.run(g, wd)
    a = snap(g)
    h2 = s.run(g, wd)
    b = snap(g)
    for h in (h1, h2):
        print("log10 res end:", np.round(np.log10(h.residual[h.i_log]), 2))
    for iz, (x, y) in enumerate(zip(a, b)):
        print(f"zone {iz}: max change over the second run")
        for k in KEYS:
            d = np.abs(y[k] - x[k])
            i = np.unravel_index(np.argmax(d), d.shape)
            print(f"  {k:3s} {d.max():10.4g} at ijk {i}  (field range {np.ptp(y[k]):.4g})")
        print("  To  by span at outlet:", np.round(np.mean(y['To'][-1], axis=-1), 2))
        print("  Vt  by span at outlet:", np.round(np.mean(y['Vt'][-1], axis=-1), 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
