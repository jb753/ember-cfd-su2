"""A stand-in SU2_CFD for tests. Behaviour is set by MOCK_SU2_MODE.

Reads the zone count from run.cfg and the points of each zone from mesh.su2,
then writes what a multizone run leaves: restart_flow_<z>.csv,
history_<z>.csv and run.csv.
"""

import os
import re
import sys

mode = os.environ.get("MOCK_SU2_MODE", "happy")

cfg = open(sys.argv[-1]).read()
nz = len(re.search(r"CONFIG_LIST= \((.*)\)", cfg).group(1).split(","))

_RMS = ["rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoW]", "rms[RhoE]"]


def zone_history(n, start=-5.0):
    for iz in range(nz):
        with open(f"history_{iz}.csv", "w") as f:
            f.write(",".join(f'"{c}"' for c in ["Time_Iter", "Outer_Iter", "Inner_Iter"] + _RMS) + "\n")
            for it in range(n):
                f.write(",".join(str(v) for v in [0, it, 0] + [start - it] * 5) + "\n")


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
    zone_history(3, start=5.0)
    print("SU2 has diverged (Residual > 10^20 detected).")
    sys.exit(1)

# Happy path: a uniform axial flow at every zone's points, and the histories.
lines = open("mesh.su2").read().split("\n")
starts = [k for k, l in enumerate(lines) if l.startswith("NPOIN=")]
assert len(starts) == nz

rho, Vx, P, gamma = 1.1, 100.0, 94000.0, 1.4
if mode == "nan":
    P = float("nan")
E = P / (gamma - 1) + 0.5 * rho * Vx**2
for iz, i in enumerate(starts):
    n = int(lines[i].split("=")[1])
    pts = [l.split() for l in lines[i + 1 : i + 1 + n]]
    with open(f"restart_flow_{iz}.csv", "w") as f:
        f.write('"PointID","x","y","z","Density","Momentum_x","Momentum_y","Momentum_z","Energy"\n')
        # SU2's Z is the machine axis.
        for x, y, z, k in pts:
            f.write(f"{k},{x},{y},{z},{rho},0.0,0.0,{rho * Vx},{E}\n")

zone_history(4)
names = ["Time_Iter", "Outer_Iter", "Inner_Iter"]
vals = [0, 0, 0]
for iz in range(nz):
    for side in ("In", "Out"):
        for q, v in (("MassFlow", 1.1), ("TotPressure", 1e5), ("TotTemperature", 300.0)):
            names.append(f"{q}{side}_{iz + 1}[{nz - 1}]")
            vals.append(v)
with open("run.csv", "w") as f:
    f.write(",".join(f'"{c}"' for c in names) + ",\n")
    for it in range(4):
        f.write(",".join(str(v) for v in [0, it, 0] + vals[3:]) + ",\n")
print("Exit Success (SU2_CFD)")
