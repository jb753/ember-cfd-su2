import stat
import sys
from pathlib import Path

import pytest

import ember.grid
import ember.patch
from ember.cases import build_duct_grid

MOCK = Path(__file__).with_name("_mock_su2.py")


@pytest.fixture
def mock_su2(tmp_path_factory):
    """Path of an executable that behaves as SU2_CFD, per MOCK_SU2_MODE."""
    exe = tmp_path_factory.mktemp("bin") / "SU2_CFD"
    exe.write_text(f"#!{sys.executable}\n" + MOCK.read_text())
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)


def duct(**kw):
    """A small duct, periodic in k unless told otherwise, at a uniform state."""
    kw = {"periodic_k": "full", **kw}
    return build_duct_grid(
        ncell=2000, cluster=False, nj=7, nk=5,
        perturb_vx=0.0, ho_frac=0.0, s_frac=0.0, vx_ramp=0.0, **kw,
    )  # fmt: skip


def two_row_duct(Omega=0.0, Alpha=0.0):
    """The small periodic duct split at mid i by a mixing plane.

    The downstream row turns at ``Omega``; the inlet swirls at ``Alpha``.
    """
    g = duct()
    b = g[0]
    Po = float(g.patches.inlet[0].Po.mean())
    To = float(g.patches.inlet[0].To.mean())
    P_out = float(g.patches.outlet[0].P.mean())

    im = b.shape[0] // 2
    up = b[: im + 1].copy(keep_patches=False)
    dn = b[im:].copy(keep_patches=False)
    up.patches["inlet"] = ember.patch.InletPatch(i=0)
    up.patches["mix"] = ember.patch.MixingPatch(i=-1)
    dn.patches["mix"] = ember.patch.MixingPatch(i=0)
    dn.patches["outlet"] = ember.patch.OutletPatch(i=-1)
    for blk in (up, dn):
        blk.patches.append(ember.patch.PeriodicPatch(k=0))
        blk.patches.append(ember.patch.PeriodicPatch(k=-1))
    dn.set_Omega(Omega)

    grid = ember.grid.Grid([up, dn])
    grid.set_L_ref(0.1)
    inlet = grid.patches.inlet[0]
    inlet.set_Po_To(Po, To)
    inlet.set_Alpha(Alpha)
    inlet.set_Beta(0.0)
    grid.patches.outlet[0].set_P(P_out)
    return grid


@pytest.fixture
def one_row():
    return duct()


@pytest.fixture
def two_row():
    return two_row_duct(Omega=100.0)
