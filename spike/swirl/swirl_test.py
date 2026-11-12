import subprocess, numpy as np
from pathlib import Path
from ember.cases import build_duct_grid
from ember.plugins.su2 import SU2Solver, write_su2_mesh, read_solution
from ember.plugins.su2._config import config_text
from ember.plugins.su2._results import write_restart

ALPHA, BETA = 20.0, 5.0
d = Path("spike/swirl/run"); d.mkdir(exist_ok=True)
g = build_duct_grid(ncell=8000, cluster=False, nj=9, nk=7)
b = g[0]; inlet = g.patches.inlet[0]
cfg_base = config_text(g, SU2Solver(n_step=300, inviscid=True))  # before the swirl, which the writer refuses
inlet.set_Alpha(ALPHA); inlet.set_Beta(BETA)

xf, yf, zf = (np.asarray(a, float)[0] for a in (b.x, b.y, b.z))      # inlet face i=0, (nj, nk)
nj, nk = xf.shape
def prof(a):   # a spanwise profile (one value per j) broadcast over the pitch
    a = np.asarray(a, float).reshape(nj, 1)
    return np.broadcast_to(a, (nj, nk)).ravel()
x, y, z = xf.ravel(), yf.ravel(), zf.ravel()
To, Po = prof(inlet.To), prof(inlet.Po)
Al, Be = np.radians(prof(inlet.Alpha)), np.radians(prof(inlet.Beta))
print("inlet nodes", x.size, "patch shape", np.shape(inlet.Alpha), "Alpha deg", np.degrees(Al).min(), np.degrees(Al).max())

# Flow direction in the polar frame (x, r, theta), then to Cartesian with theta = atan2(-z, y).
Vx, Vr, Vt = np.cos(Be)*np.cos(Al), np.sin(Be)*np.cos(Al), np.sin(Al)
th = np.arctan2(-z, y)
Vy = np.cos(th)*Vr - np.sin(th)*Vt
Vz = -np.sin(th)*Vr - np.cos(th)*Vt

write_su2_mesh(g, d/"mesh.su2"); write_restart(g, d/"solution_flow.csv")
cols = np.column_stack([x, y, z, To, Po, Vx, Vy, Vz])
hdr = "NMARK= 1\nMARKER_TAG= inlet\nNROW= %d\nNCOL= 8\n# COORD-X\tCOORD-Y\tCOORD-Z\tTOTAL_TEMPERATURE\tTOTAL_PRESSURE\tNORMAL-X\tNORMAL-Y\tNORMAL-Z\n" % len(x)
with open(d/"inlet.dat", "w") as f:
    f.write(hdr); np.savetxt(f, cols, delimiter="\t", fmt="%.15e")

cfg = cfg_base + "\nSPECIFIED_INLET_PROFILE= YES\nINLET_FILENAME= inlet.dat\n"
(d/"run.cfg").write_text(cfg)
r = subprocess.run(["../../../.local/bin/SU2_CFD", "run.cfg"], cwd=d, capture_output=True, text=True)
print("exit", r.returncode); 
if r.returncode: print(r.stdout[-600:])
read_solution(g, d/"restart_flow.csv")
for name, sl in (("inlet face", 0), ("mid", b.shape[0]//2), ("outlet face", -1)):
    print(f"{name:12s} Alpha {np.asarray(b.Alpha)[sl].min():6.2f}..{np.asarray(b.Alpha)[sl].max():6.2f}   Beta {np.asarray(b.Beta)[sl].min():6.2f}..{np.asarray(b.Beta)[sl].max():6.2f}")
