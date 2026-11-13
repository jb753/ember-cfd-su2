"""Throwaway: the plugin with a spanwise inlet profile and a radial
equilibrium outlet, inviscid, one and two rows.

    uv run python spike/mixing/run_features.py [n_step]
"""

import sys
from pathlib import Path

import numpy as np

from ember.cases import build_duct_grid
from ember.outlet import calc_radial_equilibrium
from ember.plugins.su2 import SU2Solver

sys.path.insert(0, str(Path(__file__).parent))
from mixing_spike import build_grid  # noqa: E402

EXE = str(Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD")


def span(a):
    return np.round(np.mean(np.asarray(a, dtype=float), axis=-1).ravel(), 2)


def report(g, hist, alpha_j):
    print("  target Alpha:   ", np.round(alpha_j, 2))
    print("  inlet Alpha:    ", span(g[0][0].Alpha))
    print("  outlet Alpha:   ", span(g[-1][-1].Alpha))
    out = g.patches.outlet[0]
    P = span(g[-1][-1].P)
    print("  outlet P:       ", np.round(P, 0))
    dp = calc_radial_equilibrium(out) * g[-1].fluid.P_ref
    print("  hub P (node, interior-RE estimate):", P[0], np.round(P[len(P) // 2] - dp[len(dp) // 2], 1))
    print("  P_throttle (target hub):", float(np.mean(out.P_throttle)))
    n = hist.i_log
    print("  log10 residual:", np.round(np.log10(hist.residual[n]), 2))
    print("  mdot stations:", np.round(hist.mdot_nd[n], 5))


def setup(g):
    nj = g[0].shape[1]
    alpha_j = np.linspace(0.0, 20.0, nj)
    g.patches.inlet[0].set_Alpha(alpha_j.reshape(1, nj, 1))
    g.patches.outlet[0].set_adjustment()
    return alpha_j


def main(n_step=600):
    solver = SU2Solver(executable=EXE, inviscid=True, n_step=int(n_step), n_threads=4)
    base = Path(__file__).parent

    g1 = build_duct_grid(
        ncell=20000, cluster=False, nj=17, nk=13, periodic_k="full",
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0,
    )  # fmt: skip
    a = setup(g1)
    print("one row, two passes (second starts from the first's swirl)")
    for k in range(2):
        report(g1, solver.run(g1, base / "features_one_row"), a)

    g2 = build_grid(Omega_dn=100.0, Alpha_in=0.0)
    a = setup(g2)
    print("two rows, downstream rotating")
    for k in range(2):
        report(g2, solver.run(g2, base / "features_two_row"), a)


if __name__ == "__main__":
    main(*sys.argv[1:])
