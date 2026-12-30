import stat
import sys
from pathlib import Path

import numpy as np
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


def four_block_duct(stepped=False):
    """The small duct as one row of four blocks, joined like a blade passage's.

    A block across the whole pitch at each end, and two half as wide between
    them, so the end blocks are joined over parts of a face. One of the middle
    blocks is indexed backwards in i and j, so its joins need flips.
    ``stepped`` moves the upper middle block down by one pitch: the flow domain
    is the same, but the periodic boundary steps by half a pitch at both ends of
    the middle blocks.
    """
    g = duct()
    b, inlet, outlet = g[0], g.patches.inlet[0], g.patches.outlet[0]
    ni, _, nk = b.shape
    i1, i2, km = ni // 3, 2 * ni // 3, nk // 2
    pitch = 2.0 * np.pi / float(np.mean(b.Nb))

    def cut(i, k=slice(None), turn=0.0, backwards=False):
        part = b[i, :, k].copy(keep_patches=False)
        xrt = np.stack([np.asarray(a) for a in (part.x, part.r, part.t + turn)], axis=-1)
        part.set_xrt(xrt[::-1, ::-1] if backwards else xrt)
        return part

    first = cut(slice(0, i1 + 1))
    lower = cut(slice(i1, i2 + 1), slice(0, km + 1), backwards=True)
    upper = cut(slice(i1, i2 + 1), slice(km, None), turn=-pitch if stepped else 0.0)
    last = cut(slice(i2, None))
    grid = ember.grid.Grid([first, lower, upper, last])
    for part, i in ((first, -1), (last, 0)):
        part.patches.append(ember.patch.PeriodicPatch(i=i, k=(0, km)))
        part.patches.append(ember.patch.PeriodicPatch(i=i, k=(km, -1)))
    for part in (lower, upper):
        part.patches.append(ember.patch.PeriodicPatch(i=0))
        part.patches.append(ember.patch.PeriodicPatch(i=-1))
    for part in grid:
        part.patches.append(ember.patch.PeriodicPatch(k=0))
        part.patches.append(ember.patch.PeriodicPatch(k=-1))
    first.patches["inlet"] = ember.patch.InletPatch(i=0)
    last.patches["outlet"] = ember.patch.OutletPatch(i=-1)
    first.patches["inlet"].set_Po_To(float(inlet.Po.mean()), float(inlet.To.mean()))
    first.patches["inlet"].set_Alpha(0.0)
    first.patches["inlet"].set_Beta(0.0)
    last.patches["outlet"].set_P(float(outlet.P.mean()))
    return grid


@pytest.fixture
def one_row():
    return duct()


@pytest.fixture
def two_row():
    return two_row_duct(Omega=100.0)


@pytest.fixture
def stepped():
    return four_block_duct(stepped=True)


@pytest.fixture(params=[False, True], ids=["straight", "stepped"])
def four_block(request):
    return four_block_duct(stepped=request.param)
