"""Throwaway spike: write the ember duct grid as an SU2 .su2 mesh.

Run with the ember-paper environment:
    uv run --project ../../ember-paper python mesh_duct.py ../../ember-paper/duct/scratch/duct_setup.emb duct.su2
"""

import sys

import numpy as np

import ember.grid


def main(emb_in, su2_out, stride=1):
    grid = ember.grid.Grid.read_emb(emb_in)
    assert len(grid) == 1, "spike handles a single block"
    b = grid[0]
    s = int(stride)
    # Coarsen by taking every s-th node; keep the last so the ends stay put.
    sl = [np.unique(np.append(np.arange(0, n, s), n - 1)) for n in b.shape]
    ix = np.ix_(*sl)
    x = np.asarray(b.x, dtype=float)[ix]
    y = np.asarray(b.y, dtype=float)[ix]
    z = np.asarray(b.z, dtype=float)[ix]
    ni, nj, nk = x.shape

    # Node index: C-order over (i, j, k), zero based.
    idx = np.arange(ni * nj * nk).reshape(ni, nj, nk)

    # Hexahedra in VTK order, one per cell.
    c = [
        idx[:-1, :-1, :-1],
        idx[1:, :-1, :-1],
        idx[1:, 1:, :-1],
        idx[:-1, 1:, :-1],
        idx[:-1, :-1, 1:],
        idx[1:, :-1, 1:],
        idx[1:, 1:, 1:],
        idx[:-1, 1:, 1:],
    ]
    hexes = np.stack([a.ravel() for a in c], axis=1)

    # VTK hexahedra need a right-handed ij k; flip the top/bottom faces if not.
    p = lambda n: np.array([x.ravel()[n], y.ravel()[n], z.ravel()[n]])
    h0 = hexes[0]
    vol0 = np.dot(
        np.cross(p(h0[1]) - p(h0[0]), p(h0[3]) - p(h0[0])), p(h0[4]) - p(h0[0])
    )
    if vol0 < 0:
        print("left-handed (i,j,k): swapping to make hexahedra positive")
        hexes = hexes[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    print(f"first-cell triple product {vol0:.3e}")

    def quads(face):
        """Boundary quads for one block face, as arrays of 4 node indices."""
        q = {
            "i0": (idx[0, :-1, :-1], idx[0, 1:, :-1], idx[0, 1:, 1:], idx[0, :-1, 1:]),
            "i1": (
                idx[-1, :-1, :-1],
                idx[-1, :-1, 1:],
                idx[-1, 1:, 1:],
                idx[-1, 1:, :-1],
            ),
            "j0": (idx[:-1, 0, :-1], idx[:-1, 0, 1:], idx[1:, 0, 1:], idx[1:, 0, :-1]),
            "j1": (
                idx[:-1, -1, :-1],
                idx[1:, -1, :-1],
                idx[1:, -1, 1:],
                idx[:-1, -1, 1:],
            ),
            "k0": (idx[:-1, :-1, 0], idx[1:, :-1, 0], idx[1:, 1:, 0], idx[:-1, 1:, 0]),
            "k1": (
                idx[:-1, :-1, -1],
                idx[:-1, 1:, -1],
                idx[1:, 1:, -1],
                idx[1:, :-1, -1],
            ),
        }[face]
        return np.stack([a.ravel() for a in q], axis=1)

    markers = {
        "inlet": quads("i0"),
        "outlet": quads("i1"),
        "wall": np.concatenate([quads(f) for f in ("j0", "j1", "k0", "k1")]),
    }

    with open(su2_out, "w") as f:
        f.write("NDIME= 3\n")
        f.write(f"NELEM= {len(hexes)}\n")
        np.savetxt(
            f,
            np.column_stack([np.full(len(hexes), 12), hexes, np.arange(len(hexes))]),
            fmt="%d",
        )
        f.write(f"NPOIN= {ni * nj * nk}\n")
        np.savetxt(
            f,
            np.column_stack([x.ravel(), y.ravel(), z.ravel(), np.arange(ni * nj * nk)]),
            fmt="%.9e %.9e %.9e %d",
        )
        f.write(f"NMARK= {len(markers)}\n")
        for tag, q in markers.items():
            f.write(f"MARKER_TAG= {tag}\n")
            f.write(f"MARKER_ELEMS= {len(q)}\n")
            np.savetxt(f, np.column_stack([np.full(len(q), 9), q]), fmt="%d")
    print(f"wrote {su2_out}: {len(hexes)} cells, {ni * nj * nk} nodes")


if __name__ == "__main__":
    main(*sys.argv[1:4])
