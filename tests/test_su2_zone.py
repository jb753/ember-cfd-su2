import numpy as np
import pytest

from conftest import duct, four_block_duct
from ember.plugins.su2._zone import _merge, grid_zones
from test_su2_periodic import passage

_FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def _sorted(a):
    return a[np.lexsort(np.round(a, 6).T)]


def _markers_are_the_boundary(zone):
    """The faces of the cells that only one cell has, and the marker quads."""
    faces = np.sort(zone.hexes[:, _FACES].reshape(-1, 4), axis=1)
    faces, count = np.unique(faces, axis=0, return_counts=True)
    assert count.max() == 2
    quads = np.sort(np.concatenate(list(zone.markers.values())), axis=1)
    assert len(np.unique(quads, axis=0)) == len(quads)
    return np.array_equal(faces[count == 1], np.unique(quads, axis=0))


def test_one_block_keeps_its_own_node_order(one_row):
    [zone] = grid_zones(one_row)
    b = one_row[0]
    assert np.array_equal(zone.point_of[0], np.arange(b.size).reshape(b.shape))


def test_blocks_merge_into_the_mesh_they_were_cut_from():
    [whole] = grid_zones(duct())
    [merged] = grid_zones(four_block_duct())
    assert merged.n_point == whole.n_point and len(merged.hexes) == len(whole.hexes)
    assert np.allclose(_sorted(merged.xyz), _sorted(whole.xyz), rtol=0, atol=1e-6)
    assert {k: len(v) for k, v in merged.markers.items()} == {
        k: len(v) for k, v in whole.markers.items()
    }


def test_markers_cover_the_boundary_and_nothing_else(four_block):
    [zone] = grid_zones(four_block)
    assert _markers_are_the_boundary(zone)


def test_a_step_adds_the_offset_faces_to_the_periodic_boundary():
    [straight] = grid_zones(four_block_duct())
    [stepped] = grid_zones(four_block_duct(stepped=True))
    _, nj, nk = duct()[0].shape
    for side in ("periodic_lo_0", "periodic_hi_0"):
        # Half a pitch at both ends of the middle blocks.
        added = len(stepped.markers[side]) - len(straight.markers[side])
        assert added == 2 * (nj - 1) * (nk // 2)


def test_periodic_partners_are_one_pitch_up_in_theta(four_block):
    [zone] = grid_zones(four_block)
    x, y, z = zone.xyz.T
    theta = np.arctan2(-z, y)
    lo, hi = zone.periodic_points.T
    assert np.allclose(theta[hi] - theta[lo], zone.pitch, atol=1e-5)
    # Each side of the pair is all of the points of its marker.
    assert np.array_equal(np.unique(zone.markers["periodic_lo_0"]), np.unique(lo))
    assert np.array_equal(np.unique(zone.markers["periodic_hi_0"]), np.unique(hi))


def test_gather_averages_the_copies_of_a_shared_node():
    grid = four_block_duct()
    [zone] = grid_zones(grid)
    got = zone.gather([np.full(b.shape, float(k)) for k, b in enumerate(grid)])
    # The last plane of the first block, 0, is shared with the lower middle
    # block, 1, below mid pitch, with the upper, 2, above, and with both at it.
    first = zone.point_of[0]
    assert (got[first[:-1]] == 0.0).all()
    assert np.allclose(got[first[-1]], [0.5, 0.5, 1.0, 1.0, 1.0])


def test_merge_follows_chains():
    assert _merge(6, np.array([4, 3, 5]), np.array([3, 5, 1])).tolist() == [0, 1, 2, 1, 1, 1]


def test_pair_not_one_pitch_apart_is_refused():
    grid = passage("j")
    # ember pairs patches by blade count too, so change it on the whole grid.
    grid[0].set_Nb(43)
    with pytest.raises(ValueError):
        grid_zones(grid)
