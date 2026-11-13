"""Throwaway: how the rotating-zone energy residual stall scales.

    uv run python spike/mixing/rotating_scaling.py Omega nk [n_step] [straight]

With "straight", the wall nodes next to each periodic face (k=1 and k=-2 on
j=0 and j=-1) are moved onto the tangent line through the periodic edge
node, so the wall faces either side of the periodic edge are straight.
"""

import sys
from pathlib import Path

import numpy as np

from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver

EXE = str(Path(__file__).resolve().parents[2] / ".local/bin/SU2_CFD")


def straighten(b):
    r = np.array(b.r, dtype=np.float64)
    t = np.array(b.t, dtype=np.float64)
    for j in (0, -1):
        for k_edge, k_nb in ((0, 1), (-1, -2)):
            dt = np.abs(t[:, j, k_nb] - t[:, j, k_edge])
            r[:, j, k_nb] = r[:, j, k_edge] / np.cos(dt)
    b.set_r(r.astype(np.asarray(b.r).dtype))


def main(Omega, nk, n_step=600, straight=""):
    g = build_duct_grid(
        ncell=20000 * int(nk) // 13, cluster=False, nj=17, nk=int(nk), periodic_k="full",
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0,
    )  # fmt: skip
    g[0].set_Omega(float(Omega))
    if straight:
        straighten(g[0])
    print("shape", g[0].shape)
    s = SU2Solver(executable=EXE, inviscid=True, n_step=int(n_step), n_threads=4)
    h = s.run(g, Path(__file__).parent / f"debug_scale_{Omega}_{nk}{'_straight' if straight else ''}")
    r = np.log10(h.residual[: h.i_log + 1, 4])
    print(f"Omega {Omega} nk {nk} {straight}: log10 energy res at 200/400/end:",
          np.round(r[[199, 399, -1]], 3))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
