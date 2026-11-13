"""Throwaway: run the rewritten plugin on one-row and two-row ducts, inviscid.

    uv run python spike/mixing/run_plugin.py [n_step]
"""

import sys
from pathlib import Path

import numpy as np

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver

sys.path.insert(0, str(Path(__file__).parent))
from mixing_spike import build_grid  # noqa: E402

EXE = str(Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD")


def report(grid, hist):
    for iz, b in enumerate(grid):
        for name, i in (("in ", 0), ("out", -1)):
            s = b[i]
            print(
                f"  zone {iz} {name}: P {np.mean(s.P):9.1f}  Po {np.mean(s.Po):9.1f}  "
                f"To {np.mean(s.To):6.2f}  Vx {np.mean(s.Vx):6.2f}  "
                f"Alpha {np.mean(s.Alpha):6.2f}  Alpha_rel {np.mean(s.Alpha_rel):6.2f}"
            )
    n = hist.i_log
    print("  log10 residual, last step:", np.round(np.log10(hist.residual[n]), 2))
    print("  mdot_nd stations:", np.round(hist.mdot_nd[n], 5))


def main(n_step=300):
    solver = SU2Solver(executable=EXE, inviscid=True, n_step=int(n_step), n_threads=4)
    base = Path(__file__).parent

    g1 = build_duct_grid(
        ncell=20000, cluster=False, nj=17, nk=13, periodic_k="full",
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0,
    )  # fmt: skip
    print("one row")
    report(g1, solver.run(g1, base / "plugin_one_row"))

    g2 = build_grid(Omega_dn=100.0, Alpha_in=10.0)
    print("two rows, downstream rotating at 100 rad/s, 10 deg inlet swirl")
    report(g2, solver.run(g2, base / "plugin_two_row"))


if __name__ == "__main__":
    main(*sys.argv[1:])
