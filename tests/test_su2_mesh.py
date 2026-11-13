import numpy as np
import pytest

from conftest import duct
from ember.plugins.su2 import write_su2_mesh
from ember.plugins.su2._mesh import from_su2, su2_coords, to_su2


def _read(path):
    """Parse a .su2 file into a list of zones, each (cells, points, {marker: quads})."""
    with open(path) as f:
        lines = [l for l in f.read().split("\n")]
    zones = []
    i = 0
    if lines[0].startswith("NZONE="):
        i = 1
    while i < len(lines) and lines[i].strip():
        if lines[i].startswith("IZONE="):
            i += 1
        assert lines[i].startswith("NDIME=")
        n_elem = int(lines[i + 1].split("=")[1])
        cells = np.array([l.split() for l in lines[i + 2 : i + 2 + n_elem]], dtype=int)
        i += 2 + n_elem
        n_pts = int(lines[i].split("=")[1])
        pts = np.array([l.split() for l in lines[i + 1 : i + 1 + n_pts]], dtype=float)
        i += 1 + n_pts
        n_mark = int(lines[i].split("=")[1])
        i += 1
        marks = {}
        for _ in range(n_mark):
            tag = lines[i].split("=")[1].strip()
            n = int(lines[i + 1].split("=")[1])
            marks[tag] = np.array([l.split() for l in lines[i + 2 : i + 2 + n]], dtype=int)
            i += 2 + n
        zones.append((cells, pts, marks))
    return zones


def test_one_row_is_a_plain_single_zone_mesh(tmp_path, one_row):
    # SU2's reader stops at the first IZONE= of a one-zone mesh.
    names = write_su2_mesh(one_row, tmp_path / "d.su2")
    text = (tmp_path / "d.su2").read_text()
    assert "NZONE" not in text and "IZONE" not in text
    assert names == [["inlet", "outlet", "periodic_k0_0", "periodic_k1_0", "wall_0"]]


def test_one_row_counts(tmp_path, one_row):
    ni, nj, nk = one_row[0].shape
    write_su2_mesh(one_row, tmp_path / "d.su2")
    [(cells, pts, marks)] = _read(tmp_path / "d.su2")
    assert len(cells) == (ni - 1) * (nj - 1) * (nk - 1)
    assert len(pts) == ni * nj * nk
    assert len(marks["inlet"]) == len(marks["outlet"]) == (nj - 1) * (nk - 1)
    assert len(marks["periodic_k0_0"]) == len(marks["periodic_k1_0"]) == (ni - 1) * (nj - 1)
    # Only the two j faces are left as walls.
    assert len(marks["wall_0"]) == 2 * (ni - 1) * (nk - 1)


def test_two_rows_are_two_zones_joined_by_mixing_markers(tmp_path, two_row):
    names = write_su2_mesh(two_row, tmp_path / "d.su2")
    text = (tmp_path / "d.su2").read_text()
    assert text.startswith("NZONE= 2\n") and "IZONE= 1\n" in text and "IZONE= 2\n" in text
    assert "inlet" in names[0] and "mix_out_0" in names[0]
    assert "mix_in_1" in names[1] and "outlet" in names[1]
    z0, z1 = _read(tmp_path / "d.su2")
    nj, nk = two_row[0].shape[1:]
    assert len(z0[2]["mix_out_0"]) == len(z1[2]["mix_in_1"]) == (nj - 1) * (nk - 1)


def test_points_are_in_block_order_in_su2_axes(tmp_path, two_row):
    write_su2_mesh(two_row, tmp_path / "d.su2")
    for iz, ((_, pts, _), b) in enumerate(zip(_read(tmp_path / "d.su2"), two_row)):
        X, Y, Z = su2_coords(b, iz)
        assert np.allclose(pts[:, 0], X, rtol=0, atol=1e-12)
        assert np.allclose(pts[:, 1], Y, rtol=0, atol=1e-12)
        assert np.allclose(pts[:, 2], Z, rtol=0, atol=1e-12)
        assert (pts[:, 3] == np.arange(len(pts))).all()


def test_only_wall_nodes_beside_the_periodic_faces_move(two_row):
    for iz, b in enumerate(two_row):
        x, y, z = (np.asarray(a, dtype=float) for a in (b.x, b.y, b.z))
        X, Y, Z = (a.reshape(b.shape) for a in su2_coords(b, iz))
        moved = np.abs(np.stack([X, Y, Z]) - np.stack(to_su2(x, y, z))).max(axis=0) > 0
        # Periodic pair on k, walls on j: the nodes at k=1 and k=-2 of j=0, -1.
        expect = np.zeros(b.shape, bool)
        expect[:, [0, -1], 1] = True
        expect[:, [0, -1], -2] = True
        assert np.array_equal(moved, expect)
        # Far below a cell.
        r = np.hypot(y, z)
        dr = np.max(np.abs(np.hypot(X, Y) - r))
        assert 0 < dr < 1e-2 * float(np.ptp(r))


def test_su2_angle_about_z_is_embers_theta(one_row):
    b = one_row[0]
    x, y, z = (np.asarray(a, dtype=float).ravel() for a in (b.x, b.y, b.z))
    X, Y, _ = to_su2(x, y, z)
    assert np.allclose(np.arctan2(Y, X), np.asarray(b.t, dtype=float).ravel(), atol=1e-6)
    assert np.allclose(from_su2(*to_su2(x, y, z)), (x, y, z))


def test_all_hexahedra_have_positive_volume(tmp_path, two_row):
    write_su2_mesh(two_row, tmp_path / "d.su2")
    for cells, pts, _ in _read(tmp_path / "d.su2"):
        xyz = pts[:, :3]
        h = cells[:, 1:9]
        v = np.einsum(
            "ij,ij->i",
            np.cross(xyz[h[:, 1]] - xyz[h[:, 0]], xyz[h[:, 3]] - xyz[h[:, 0]]),
            xyz[h[:, 4]] - xyz[h[:, 0]],
        )
        assert (v > 0).all()


def test_two_blocks_in_one_row_are_refused(tmp_path):
    grid = duct()
    b = grid[0]
    grid.append(b.copy())
    with pytest.raises((NotImplementedError, ValueError)):
        write_su2_mesh(grid, tmp_path / "d.su2")


def test_a_row_without_periodic_k_faces_is_refused(tmp_path):
    # SU2 finds the spanwise sections from the periodic markers.
    with pytest.raises(ValueError, match="periodic pair"):
        write_su2_mesh(duct(periodic_k=None), tmp_path / "d.su2")


def test_part_face_periodic_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_su2_mesh(duct(periodic_k="hmesh"), tmp_path / "d.su2")
