"""Move a flow solution between an ember grid and SU2's restart files.

There is one restart file per zone, ``<stem>_<z>.csv``, one row per mesh point
in the order the mesh writer put them: ``PointID, x, y, z, Density,
Momentum_x, Momentum_y, Momentum_z, Energy``, then ``Nu_Tilde`` for a
turbulent run and ``Grid_Velocity_*`` for a rotating zone. The values are
dimensional, the velocity is absolute, and coordinates and vectors are in SU2's
frame (see :func:`ember.plugins.su2._mesh.to_su2`).

ember's ``Grid.set_conserved_cart_unstr`` and ``set_primitive_cart_unstr`` are
not used. The first assumes the energy is on the grid's own thermodynamic
datum, which another solver's is not. Both find the node correspondence by
matching coordinates, which is ambiguous for a grid symmetric under a
reflection (a sector duct, say): the mirror image fits as well as the identity
and a wrong node mapping is returned without a warning. Here the mapping is
known, since the mesh writer fixes the point order, so the file's points are
checked against the zone's and the fields are set directly. A node shared by
several blocks is one point: its copies are averaged on the way out, and all
set to the point's value on the way back. The energy
is turned into pressure, which is datum-free, assuming the perfect gas that
the config declares.
"""

import numpy as np

from ember import util
from ember.grid import DivergenceError

from ember.plugins.su2._mesh import from_su2, su2_coords, to_su2
from ember.plugins.su2._zone import grid_zones

# Spalart-Allmaras constant in fv1 = chi^3 / (chi^3 + cv1^3).
_CV1 = 7.1


def zone_path(workdir, stem, iz):
    """The file SU2 reads or writes for zone ``iz``: ``<stem>_<iz>.csv``."""
    return workdir / f"{stem}_{iz}.csv"


def _read_restart(path):
    with open(path) as f:
        header = f.readline()
    names = [n.strip().strip('"').strip() for n in header.split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {n: data[:, i] for i, n in enumerate(names)}


def _gamma(zone):
    block = zone.blocks[0]
    return float(np.mean(block.cp) / np.mean(block.cv))


def read_solution(grid, workdir, stem, zones=None):
    """Read SU2's restart files ``<stem>_<z>.csv`` into ``grid``, in place.

    Every zone is read and checked before any block is changed, so a failure
    leaves the grid as it was.

    Raises
    ------
    DivergenceError
        If a solution is not finite, or has non-positive density or pressure.
    ValueError
        If a file's points are not its zone's, in the order the mesh
        was written.
    """
    zones = grid_zones(grid) if zones is None else zones
    fields = [_read_zone(z, zone_path(workdir, stem, z.iz)) for z in zones]
    for zone, f in zip(zones, fields):
        for block, point in zip(zone.blocks, zone.point_of):
            _set_block(block, point, *f)
    return grid


def _read_zone(zone, path):
    cols = _read_restart(path)

    xyz = np.column_stack(from_su2(cols["x"], cols["y"], cols["z"]))
    # The coordinates SU2 was given, which differ from the grid's at the wall
    # nodes next to the periodic boundary.
    given = zone.su2_xyz
    if xyz.shape != given.shape:
        raise ValueError(f"{path} has {len(xyz)} points but the zone has {len(given)}")
    # Compare to a small fraction of the zone's size rather than exactly.
    tol = 1e-5 * float(np.ptp(given, axis=0).max())
    if np.abs(xyz - given).max() > tol:
        raise ValueError(f"The points in {path} are not the zone's points in order")

    rho = cols["Density"]
    mom = np.column_stack(
        from_su2(cols["Momentum_x"], cols["Momentum_y"], cols["Momentum_z"])
    )
    E = cols["Energy"]
    V = mom / rho[:, None]
    P = (_gamma(zone) - 1.0) * (E - 0.5 * rho * np.sum(V * V, axis=1))

    if not (np.isfinite(rho).all() and np.isfinite(P).all() and np.isfinite(V).all()):
        raise DivergenceError(f"SU2 solution in {path} is not finite")
    if (rho <= 0.0).any() or (P <= 0.0).any():
        raise DivergenceError(
            f"SU2 solution in {path} has non-physical density or pressure"
        )

    return rho, P, V, cols.get("Nu_Tilde")


def _set_block(block, point, rho, P, V, nu_tilde):
    """Set one block from the zone's fields; ``point`` maps its nodes to them."""
    shape = tuple(block.shape)
    point = point.ravel()
    rho = rho[point]

    def field(a):
        return np.asarray(a).reshape(shape).astype(np.float32)

    # Velocity into the block's polar frame (x, r, theta), at the block's own
    # nodes, not the slightly moved ones SU2 was given: the identity alignment.
    own_xyz = np.column_stack(
        [np.asarray(a, dtype=float).ravel() for a in (block.x, block.y, block.z)]
    )
    _, Vxrt = util.cart_to_pol(own_xyz, V[point], (0, 1, 2), (1, 1, 1))

    block.set_P_rho(field(P[point]), field(rho))
    block.set_Vx(field(Vxrt[:, 0]))
    block.set_Vr(field(Vxrt[:, 1]))
    block.set_Vt(field(Vxrt[:, 2]))
    if nu_tilde is not None:
        _set_mu_turb(block, rho, nu_tilde[point], shape)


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


def write_restart(grid, workdir, stem, viscous=False, mu_turb_ratio=10.0, zones=None):
    """Write the grid's flow state as SU2 restart files ``<stem>_<z>.csv``.

    The points are each zone's in the order the mesh was written, which is what
    SU2 matches the file to. The state is dimensional, with the energy
    of the perfect gas the config declares, and the velocity absolute. For a
    viscous run ``Nu_Tilde`` is taken from the block's turbulent viscosity,
    or, if the block has none, from ``mu_turb / mu = mu_turb_ratio``, the
    freestream ratio in the config.

    Raises
    ------
    ValueError
        If the grid's state is not finite or not physical, so that SU2 would
        be handed a field it cannot start from.
    """
    zones = grid_zones(grid) if zones is None else zones
    for zone in zones:
        _write_zone(zone, zone_path(workdir, stem, zone.iz), viscous, mu_turb_ratio)


def _write_zone(zone, path, viscous, mu_turb_ratio):
    def field(name):
        return zone.gather([getattr(b, name) for b in zone.blocks])

    X, Y, Z = su2_coords(zone)
    rho, P = field("rho"), field("P")
    V = np.column_stack(to_su2(field("Vx"), field("Vy"), field("Vz")))

    if not (np.isfinite(rho).all() and np.isfinite(P).all() and np.isfinite(V).all()):
        raise ValueError("The grid's flow state is not finite")
    if (rho <= 0.0).any() or (P <= 0.0).any():
        raise ValueError("The grid's flow state has non-positive density or pressure")

    E = P / (_gamma(zone) - 1.0) + 0.5 * rho * np.sum(V * V, axis=1)

    names = ["PointID", "x", "y", "z", "Density",
             "Momentum_x", "Momentum_y", "Momentum_z", "Energy"]  # fmt: skip
    cols = [np.arange(X.size), X, Y, Z, rho,
            rho * V[:, 0], rho * V[:, 1], rho * V[:, 2], E]  # fmt: skip

    if viscous:
        mu = float(np.mean(zone.blocks[0].mu))
        try:
            mu_turb = field("mu_turb")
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
