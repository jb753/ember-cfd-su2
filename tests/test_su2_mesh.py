import numpy as np
import pytest

from ember.cases import build_duct_grid
from ember.plugins.su2 import write_su2_mesh


def _small_duct():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5)


def _read(path):
    """Parse a .su2 file into (cells, points, {marker: quads})."""
    with open(path) as f:
        lines = f.read().split("\n")
    n_elem = int(lines[1].split("=")[1])
    cells = np.array([l.split() for l in lines[2 : 2 + n_elem]], dtype=int)
    i = 2 + n_elem
    n_pts = int(lines[i].split("=")[1])
    pts = np.array([l.split() for l in lines[i + 1 : i + 1 + n_pts]], dtype=float)
    i += 1 + n_pts
    n_mark = int(lines[i].split("=")[1])
    i += 1
    marks = {}
    for _ in range(n_mark):
        tag = lines[i].split("=")[1].strip()
        n = int(lines[i + 1].split("=")[1])
        marks[tag] = np.array(
            [l.split() for l in lines[i + 2 : i + 2 + n]], dtype=int
        )
        i += 2 + n
    return cells, pts, marks


def test_duct_mesh_counts_and_markers(tmp_path):
    grid = _small_duct()
    ni, nj, nk = grid[0].shape
    names = write_su2_mesh(grid, tmp_path / "d.su2")
    cells, pts, marks = _read(tmp_path / "d.su2")

    assert names == ["inlet", "outlet", "wall"]
    assert len(cells) == (ni - 1) * (nj - 1) * (nk - 1)
    assert len(pts) == ni * nj * nk
    assert len(marks["inlet"]) == len(marks["outlet"]) == (nj - 1) * (nk - 1)
    assert len(marks["wall"]) == 2 * (ni - 1) * ((nj - 1) + (nk - 1))


def test_points_are_in_block_order(tmp_path):
    grid = _small_duct()
    write_su2_mesh(grid, tmp_path / "d.su2")
    _, pts, _ = _read(tmp_path / "d.su2")
    b = grid[0]
    assert np.allclose(pts[:, 0], np.asarray(b.x).ravel())
    assert (pts[:, 3] == np.arange(len(pts))).all()


def test_all_hexahedra_have_positive_volume(tmp_path):
    grid = _small_duct()
    write_su2_mesh(grid, tmp_path / "d.su2")
    cells, pts, _ = _read(tmp_path / "d.su2")
    xyz = pts[:, :3]
    h = cells[:, 1:9]
    # Triple product at one corner of every cell, as the writer checks one.
    v = np.einsum(
        "ij,ij->i",
        np.cross(xyz[h[:, 1]] - xyz[h[:, 0]], xyz[h[:, 3]] - xyz[h[:, 0]]),
        xyz[h[:, 4]] - xyz[h[:, 0]],
    )
    assert (v > 0).all()


def test_more_than_one_block_is_refused(tmp_path):
    grid = _small_duct()
    grid.append(grid[0].copy())
    with pytest.raises(NotImplementedError):
        write_su2_mesh(grid, tmp_path / "d.su2")


def _periodic_duct():
    return build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5, periodic_k="full")


def test_periodic_duct_has_a_marker_per_k_face(tmp_path):
    grid = _periodic_duct()
    ni, nj, nk = grid[0].shape
    names = write_su2_mesh(grid, tmp_path / "d.su2")
    _, _, marks = _read(tmp_path / "d.su2")
    assert names == ["inlet", "outlet", "periodic_k0", "periodic_k1", "wall"]
    assert len(marks["periodic_k0"]) == len(marks["periodic_k1"]) == (ni - 1) * (nj - 1)
    # Only the two j faces are left as walls.
    assert len(marks["wall"]) == 2 * (ni - 1) * (nk - 1)


def test_part_face_periodic_is_refused(tmp_path):
    grid = build_duct_grid(ncell=2000, cluster=False, nj=7, nk=5, periodic_k="hmesh")
    with pytest.raises(ValueError):
        write_su2_mesh(grid, tmp_path / "d.su2")
