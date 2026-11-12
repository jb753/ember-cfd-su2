"""Move a flow solution between an ember grid and SU2's restart files.

``read_solution`` reads SU2's ``restart_flow.csv`` into the grid;
``write_restart`` writes the grid's state as the file SU2 starts from.

SU2 writes one row per mesh point, in the order the mesh writer put them:
``PointID, x, y, z, Density, Momentum_x, Momentum_y, Momentum_z, Energy`` and,
for a turbulent run, ``Nu_Tilde``. The values are dimensional.

ember's ``Grid.set_conserved_cart_unstr`` and ``set_primitive_cart_unstr`` are
not used. The first assumes the energy is on the grid's own thermodynamic
datum, which another solver's is not. Both find the node correspondence by
matching coordinates, which is ambiguous for a grid symmetric under a
reflection (a sector duct, say): the mirror image fits as well as the identity
and a wrong node mapping is returned without a warning. Here the mapping is
known, since the mesh writer fixes the point order, so the file's points are
checked against the block's nodes and the fields are set directly. The energy
is turned into pressure, which is datum-free, assuming the perfect gas that
the config declares.
"""

import numpy as np

from ember import util
from ember.grid import DivergenceError

# Spalart-Allmaras constant in fv1 = chi^3 / (chi^3 + cv1^3).
_CV1 = 7.1


def _read_restart(path):
    with open(path) as f:
        header = f.readline()
    names = [n.strip().strip('"').strip() for n in header.split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {n: data[:, i] for i, n in enumerate(names)}


def read_solution(grid, path):
    """Read the SU2 restart file at ``path`` into ``grid``, in place.

    Raises
    ------
    DivergenceError
        If the solution is not finite, or has non-positive density or
        pressure.
    ValueError
        If the file's points are not the block's nodes, in the order the mesh
        was written.
    """
    if len(grid) != 1:
        raise NotImplementedError("one block only")
    cols = _read_restart(path)
    block = grid[0]
    shape = tuple(block.shape)

    xyz = np.column_stack([cols["x"], cols["y"], cols["z"]])
    block_xyz = np.column_stack(
        [np.asarray(a, dtype=float).ravel() for a in (block.x, block.y, block.z)]
    )
    if xyz.shape != block_xyz.shape:
        raise ValueError(
            f"{path} has {len(xyz)} points but the block has {len(block_xyz)} nodes"
        )
    # float32 coordinates were written to ~9 digits, so compare to a small
    # fraction of the block size rather than exactly.
    tol = 1e-5 * float(np.ptp(block_xyz, axis=0).max())
    if np.abs(xyz - block_xyz).max() > tol:
        raise ValueError(f"The points in {path} are not the block's nodes in order")

    gamma = float(np.mean(block.cp) / np.mean(block.cv))
    rho = cols["Density"]
    mom = np.column_stack([cols["Momentum_x"], cols["Momentum_y"], cols["Momentum_z"]])
    E = cols["Energy"]

    V = mom / rho[:, None]
    P = (gamma - 1.0) * (E - 0.5 * rho * np.sum(V * V, axis=1))

    if not (np.isfinite(rho).all() and np.isfinite(P).all() and np.isfinite(V).all()):
        raise DivergenceError(f"SU2 solution in {path} is not finite")
    if (rho <= 0.0).any() or (P <= 0.0).any():
        raise DivergenceError(
            f"SU2 solution in {path} has non-physical density or pressure"
        )

    # Velocity into the block's polar frame (x, r, theta), at the block's own
    # nodes: the identity alignment.
    _, Vxrt = util.cart_to_pol(block_xyz, V, (0, 1, 2), (1, 1, 1))

    def field(a):
        return np.asarray(a).reshape(shape).astype(np.float32)

    block.set_P_rho(field(P), field(rho))
    block.set_Vx(field(Vxrt[:, 0]))
    block.set_Vr(field(Vxrt[:, 1]))
    block.set_Vt(field(Vxrt[:, 2]))

    if "Nu_Tilde" in cols:
        _set_mu_turb(block, rho, cols["Nu_Tilde"], shape)
    return grid


def _set_mu_turb(block, rho, nu_tilde, shape):
    """Turbulent viscosity from the Spalart-Allmaras working variable."""
    mu = float(np.mean(block.mu))
    chi = rho * nu_tilde / mu
    fv1 = chi**3 / (chi**3 + _CV1**3)
    mu_turb = np.maximum(rho * nu_tilde * fv1, 0.0)
    block.set_mu_turb(mu_turb.reshape(shape).astype(np.float32))


def _nu_tilde_from_mu_turb(rho, mu_turb, mu):
    """Invert ``mu_turb = rho nu_tilde fv1(chi)``, ``chi = rho nu_tilde / mu``.

    With ``m = mu_turb / mu`` this is ``chi^4 / (chi^3 + cv1^3) = m``, which is
    increasing in ``chi``, so it is solved by bisection. ``chi = m + cv1``
    always brackets it from above.
    """
    m = mu_turb / mu
    lo = np.zeros_like(m)
    hi = m + _CV1
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        g = mid**4 / (mid**3 + _CV1**3)
        too_big = g > m
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    chi = 0.5 * (lo + hi)
    return chi * mu / rho


def write_restart(grid, path, viscous=False, mu_turb_ratio=10.0):
    """Write the grid's flow state as an SU2 restart file at ``path``.

    The points are the block's nodes in the order the mesh was written, which
    is what SU2 matches the file to. The state is dimensional, with the energy
    of the perfect gas the config declares. For a viscous run ``Nu_Tilde`` is
    taken from the block's turbulent viscosity, or, if the block has none,
    from ``mu_turb / mu = mu_turb_ratio``, the freestream ratio in the config.

    Raises
    ------
    ValueError
        If the grid's state is not finite or not physical, so that SU2 would
        be handed a field it cannot start from.
    """
    if len(grid) != 1:
        raise NotImplementedError("one block only")
    block = grid[0]

    def flat(a):
        return np.asarray(a, dtype=float).ravel()

    x, y, z = flat(block.x), flat(block.y), flat(block.z)
    rho, P = flat(block.rho), flat(block.P)
    V = np.column_stack([flat(block.Vx), flat(block.Vy), flat(block.Vz)])

    if not (np.isfinite(rho).all() and np.isfinite(P).all() and np.isfinite(V).all()):
        raise ValueError("The grid's flow state is not finite")
    if (rho <= 0.0).any() or (P <= 0.0).any():
        raise ValueError("The grid's flow state has non-positive density or pressure")

    gamma = float(np.mean(block.cp) / np.mean(block.cv))
    E = P / (gamma - 1.0) + 0.5 * rho * np.sum(V * V, axis=1)

    names = ["PointID", "x", "y", "z", "Density",
             "Momentum_x", "Momentum_y", "Momentum_z", "Energy"]  # fmt: skip
    cols = [np.arange(x.size), x, y, z, rho,
            rho * V[:, 0], rho * V[:, 1], rho * V[:, 2], E]  # fmt: skip

    if viscous:
        mu = float(np.mean(block.mu))
        try:
            mu_turb = flat(block.mu_turb)
        except ValueError:
            mu_turb = np.full_like(rho, mu_turb_ratio * mu)
        names.append("Nu_Tilde")
        cols.append(_nu_tilde_from_mu_turb(rho, mu_turb, mu))

    np.savetxt(
        path,
        np.column_stack(cols),
        delimiter=",",
        header=",".join(f'"{n}"' for n in names),
        comments="",
        fmt=["%d"] + ["%.15e"] * (len(names) - 1),
    )
