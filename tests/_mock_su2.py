"""A stand-in SU2_CFD for tests. Behaviour is set by MOCK_SU2_MODE."""

import os
import sys

mode = os.environ.get("MOCK_SU2_MODE", "happy")

if mode == "badmatch":
    # SU2 prints this at start-up when the periodic nodes do not pair, and
    # carries on as if nothing were wrong.
    for k in range(3):
        print(f"   Bad match for point {8126 + k}.\tNearest donor distance: 1.1072115175e-01.")
    print("\n !!! Warning !!!")
    print("Bad matches found. Computation will continue, but be cautious.")
    mode = "happy"

if mode == "error":
    print("Error in CConfig: unknown option FOO")
    sys.exit(1)

if mode == "diverge":
    with open("history.csv", "w") as f:
        f.write('"Inner_Iter","rms[Rho]","rms[RhoU]","rms[RhoV]","rms[RhoW]","rms[RhoE]"\n')
        for i in range(3):
            f.write(f"{i},{5.0 + i},{5.0},{5.0},{5.0},{5.0}\n")
    print("SU2 has diverged (Residual > 10^20 detected).")
    sys.exit(1)

# Happy path: a uniform field at the mesh points, and a history.
lines = open("mesh.su2").read().split("\n")
i = next(k for k, l in enumerate(lines) if l.startswith("NPOIN="))
n = int(lines[i].split("=")[1])
pts = [l.split() for l in lines[i + 1 : i + 1 + n]]

rho, Vx, P, gamma = 1.1, 100.0, 94000.0, 1.4
if mode == "nan":
    P = float("nan")
E = P / (gamma - 1) + 0.5 * rho * Vx**2
with open("restart_flow.csv", "w") as f:
    f.write('"PointID","x","y","z","Density","Momentum_x","Momentum_y","Momentum_z","Energy"\n')
    for x, y, z, k in pts:
        f.write(f"{k},{x},{y},{z},{rho},{rho * Vx},0.0,0.0,{E}\n")

cols = [
    "Time_Iter", "Outer_Iter", "Inner_Iter",
    "rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]",
    "Avg_Massflow(inlet)", "Avg_Massflow(outlet)",
    "Avg_TotalTemp(inlet)", "Avg_TotalTemp(outlet)",
    "Avg_TotalPress(inlet)", "Avg_TotalPress(outlet)",
]  # fmt: skip
with open("history.csv", "w") as f:
    f.write(",".join(f'"{c}"' for c in cols) + "\n")
    for it in range(4):
        v = [0, 0, it, -5 - it, -5, -5, -5, -3, 1.1, -1.1, 300, 300, 1e5, 9.9e4]
        f.write(",".join(str(a) for a in v) + "\n")
print("Exit Success (SU2_CFD)")
