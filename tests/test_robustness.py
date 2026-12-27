# SPDX-License-Identifier: BSD-3-Clause
"""Coordinates far from the origin, small length units, large concave polygons,
strongly graded meshes, and other cases that used to give wrong results."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from scipy.sparse import csc_array
from scipy.spatial import Delaunay

import quickpaver as qp
from quickpaver import _quickpaver as rs
from quickpaver._grid import (
    TriMesh,
    _grow_selections,
    binary_dilation,
    resample_grid,
)

UTM = (6.5e5, 4.8e6)


def _mesh(points, size=100.0, offset=(0.0, 0.0), dtype=float) -> TriMesh:
    p = np.r_[[[0, 0], [size, 0], [size, size], [0, size]], points]
    tri = Delaunay(p).simplices
    p = (p + offset).astype(dtype)
    q = p[tri].astype(float) - p[tri][:, :1]
    area = 0.5 * np.abs(q[:, 1, 0] * q[:, 2, 1] - q[:, 2, 0] * q[:, 1, 1])
    return TriMesh(p, tri, np.zeros((len(tri), 3)), area)


def _random_mesh(n, seed, size=100.0, **kwargs) -> TriMesh:
    pts = np.random.default_rng(seed).uniform(0, size, (n, 2))
    return _mesh(pts, size, **kwargs)


def _coast(n: int, seed: int = 0) -> shapely.Polygon:
    """Concave polygon with ``n`` vertices and two holes, in [0, 100]^2."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = np.arange(1, 25)
    waves = np.cos(t[:, None] * k + rng.uniform(0, 6, 24)) / k**1.3
    r = 33 + 4 * waves.sum(axis=1)
    p = shapely.Polygon(np.c_[50 + r * np.cos(t), 50 + r * np.sin(t)])
    assert p.is_valid
    holes = [shapely.Point(45, 52).buffer(7), shapely.Point(63, 50).buffer(4)]
    return p.difference(shapely.union_all(holes))


def _row_sums(w) -> np.ndarray:
    return np.asarray(w.sum(axis=1)).ravel()


# --------------------------------------------------------------------------- #
# transfer matrices
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("size", [100.0, 10.0])
def test_transfer_far_from_origin(size) -> None:
    """Areas used to be summed in absolute coordinates: errors up to 67 %."""
    near = [_random_mesh(n, n, size) for n in (400, 300)]
    far = [_random_mesh(n, n, size, offset=UTM) for n in (400, 300)]
    ref = qp.compute_transfer_matrix(near[0], near[1])
    w = qp.compute_transfer_matrix(far[0], far[1], is_sanity_check=True)
    np.testing.assert_allclose(_row_sums(w), 1.0, rtol=0, atol=1e-11)
    assert abs(w - ref).max() < 1e-6  # the vertices themselves are rounded
    polys = [shapely.get_parts(m.to_shapely()) for m in far]
    np.testing.assert_allclose(
        qp.compute_transfer_matrix(polys[0], polys[1]).toarray(),
        w.toarray(),
        atol=1e-11,
    )


def test_intersections_far_from_origin() -> None:
    a, b = (_random_mesh(60, s, offset=UTM) for s in (0, 1))
    _, src, tgt, ix = qp.compute_transfer_matrix_with_intersections(a, b)
    pa, pb = (shapely.get_parts(m.to_shapely()) for m in (a, b))
    ref = shapely.intersection(pa[src], pb[tgt])
    np.testing.assert_allclose(shapely.area(ix), shapely.area(ref), atol=1e-6)
    assert np.max(shapely.distance(shapely.centroid(ix), pa[src])) < 1e-6


@pytest.mark.parametrize("scale", [1.0, 1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("theta", [0.0, 20.0])
def test_transfer_in_small_units(scale, theta) -> None:
    src = qp.RectilinearGrid(dx=scale, dy=scale, nx=12, ny=12)
    tgt = qp.RectilinearGrid(dx=0.7 * scale, dy=0.7 * scale, nx=40, ny=40, theta=theta)
    for a, b in [
        (src, tgt),
        (src, tgt.to_shapely()),
        (src.to_shapely(), tgt.to_shapely()),
    ]:
        w = qp.compute_transfer_matrix(a, b)
        np.testing.assert_allclose(_row_sums(w), 1.0, atol=1e-11)


def test_concave_corner_in_small_units() -> None:
    s = 1e-9
    ell = shapely.Polygon(
        s * np.array([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], float)
    )
    w = qp.compute_transfer_matrix(
        [ell], [shapely.box(0, 0, s, s), shapely.box(s, s, 2 * s, 2 * s)]
    )
    np.testing.assert_allclose(w.toarray(), [[1 / 3, 0.0]], atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_trimesh_dtypes(dtype) -> None:
    mesh = _random_mesh(30, 0, dtype=dtype)
    grid = qp.RectilinearGrid(cx=50, cy=50, dx=10, dy=10, nx=10, ny=10)
    ref = TriMesh(
        mesh.verts_xy.astype(float),
        mesh.tri_verts,
        mesh.edge_lengths_m,
        mesh.tri_area_m2,
    )
    for other in (grid, ref):
        np.testing.assert_array_equal(
            qp.compute_transfer_matrix(other, mesh).toarray(),
            qp.compute_transfer_matrix(other, ref).toarray(),
        )


def test_integer_mesh_rotation() -> None:
    verts = np.array([[0, 0], [10, 0], [0, 10]])
    m = TriMesh(verts, np.array([[0, 1, 2]]), np.zeros((1, 3)), np.array([50.0]))
    out = m.transform(rot_deg=45.0, x=0.5, origin=(0, 0)).verts_xy
    h = 10 / np.sqrt(2)
    np.testing.assert_allclose(out, [[0.5, 0], [h + 0.5, h], [-h + 0.5, h]], atol=1e-12)


@pytest.mark.parametrize("n_vertices", [40, 3000])
@pytest.mark.parametrize("offset", [(0.0, 0.0), UTM])
@pytest.mark.parametrize("kind", ["grid", "trimesh", "polygons"])
def test_large_concave_polygon_matches_geos(n_vertices, offset, kind) -> None:
    poly = shapely.affinity.translate(_coast(n_vertices), *offset)
    if kind == "grid":
        grid = qp.RectilinearGrid(
            cx=48 + offset[0], cy=51 + offset[1], dx=2, dy=3, nx=45, ny=31, theta=12.0
        )
        cells = shapely.get_parts(grid.to_shapely())
    else:
        grid = _random_mesh(600, 2, offset=offset)
        cells = shapely.get_parts(grid.to_shapely())
        if kind == "polygons":
            grid = cells
    # an empty polygon next to the large one must be harmless
    targets = [shapely.Polygon(), poly]
    clip = shapely.intersection(cells, poly)
    ref = shapely.area(clip) / shapely.area(cells)
    atol = 1e-11 if offset[0] == 0 else 1e-7
    w = qp.compute_transfer_matrix(grid, targets).toarray()
    np.testing.assert_allclose(w[:, 1], ref, atol=atol)
    assert not w[:, 0].any()
    # polygon as the source, with a mask
    mask = np.arange(len(cells)) % 3 > 0
    wt = qp.compute_transfer_matrix([poly], grid, target_grid_mask=mask)
    np.testing.assert_allclose(
        wt.toarray()[0], np.where(mask, shapely.area(clip) / poly.area, 0), atol=atol
    )
    # geometry, sorted like the matrix-only call
    w2, src, _, ix = qp.compute_transfer_matrix_with_intersections(grid, targets)
    np.testing.assert_allclose(w2.toarray(), w, atol=1e-15)
    assert np.all(np.diff(src) > 0)
    diff = shapely.area(shapely.symmetric_difference(ix, clip[src]))
    assert diff.max() < (1e-10 if offset[0] == 0 else 1e-6)


def test_large_convex_polygon_over_many_cells() -> None:
    disk = shapely.Point(50, 50).buffer(40, quad_segs=300)
    grid = qp.RectilinearGrid(cx=50, cy=50, dx=1, dy=1, nx=90, ny=90, theta=5)
    cells = shapely.get_parts(grid.to_shapely())
    ref = shapely.intersection(cells, disk)
    w, src, _, ix = qp.compute_transfer_matrix_with_intersections(grid, [disk])
    np.testing.assert_allclose(w.toarray()[:, 0], shapely.area(ref), atol=1e-12)
    assert shapely.area(shapely.symmetric_difference(ix, ref[src])).max() < 1e-11


def test_strongly_graded_meshes() -> None:
    """Uses the box tree of the bounding-box join: same weights as an STRtree
    join followed by GEOS intersections."""

    def graded(seed):
        rng = np.random.default_rng(seed)
        fine = rng.normal(50, 1e-3, (4000, 2))
        return _mesh(np.r_[rng.uniform(0, 100, (50, 2)), fine])

    a, b = graded(0), graded(1)
    w = qp.compute_transfer_matrix(a, b)
    pa, pb = (shapely.get_parts(m.to_shapely()) for m in (a, b))
    j, i = shapely.STRtree(pa).query(pb, predicate="intersects")
    area = shapely.area(shapely.intersection(pa[i], pb[j]))
    ref = csc_array((area / a.tri_area_m2[i], (i, j)), shape=w.shape)
    assert abs(w - ref).max() < 1e-6


def test_no_spurious_entries_between_neighbours() -> None:
    verts, _, _ = qp.gen_polygonal_tiling_arrays(
        shapely.box(100, 100, 200, 200), qp.PolygonType.TRIANGLE, 7.0
    )
    polys = shapely.polygons(verts)
    w = qp.compute_transfer_matrix(polys, polys)
    assert w.nnz == len(polys)


# --------------------------------------------------------------------------- #
# tilings
# --------------------------------------------------------------------------- #


def test_vertices_of_irregular_tiling_are_not_moved() -> None:
    """Vertices used to chain along x and snap to the smallest abscissa."""
    rng = np.random.default_rng(0)
    box = shapely.box(0, 0, 100, 100)
    cells = shapely.get_parts(
        shapely.voronoi_polygons(
            shapely.MultiPoint(rng.uniform(0, 100, (5000, 2))), extend_to=box
        )
    )
    raw = np.concatenate([shapely.get_coordinates(c)[:-1] for c in cells])
    for n_decimals in (2, 4):
        tol = 10.0**-n_decimals
        coords, _, idx, _ = qp.extract_tiling_vertices(cells, n_decimals)
        assert np.abs(coords[idx] - raw).max() <= 1.5 * tol
        # lexicographic order
        d = np.diff(coords, axis=0)
        assert np.all((d[:, 0] > 0) | ((d[:, 0] == 0) & (d[:, 1] > 0)))
    assert len(coords) == len(np.unique(raw.round(7), axis=0))


@pytest.mark.parametrize("poly_type", list(qp.PolygonType))
def test_vertices_of_rotated_tiling(poly_type) -> None:
    tiles, adj = qp.gen_polygonal_tiling(
        shapely.box(0, 0, 60, 60), poly_type, 2.0, rot_deg=13.0
    )
    raw = shapely.get_coordinates(shapely.get_parts(tiles))
    coords, v2p, idx, p2v = qp.extract_tiling_vertices(tiles)
    assert len(coords) == len(np.unique(raw.round(6), axis=0))
    ring = np.concatenate([shapely.get_coordinates(t)[:-1] for t in tiles.geoms])
    assert np.abs(coords[idx] - ring).max() <= 0.5e-2 + 1e-9
    _, e2p, _ = qp.extract_tiling_edge_centers(tiles)
    shared = {tuple(p) for p in e2p.values() if len(p) == 2}
    assert shared == {(i, j) for i, n in adj.items() for j in n if i < j}


def test_shared_vertex_adjacency_of_small_tiles() -> None:
    tiles = [shapely.box(i * 1e-3, 0, (i + 1) * 1e-3, 1e-3) for i in range(4)]
    adj = qp.adjacency_by_shared_vertices(tiles, n_decimals=6)
    assert adj == {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}


def test_empty_surface() -> None:
    for f in (qp.gen_polygonal_tiling, qp.gen_polygonal_tiling_arrays):
        with pytest.raises(ValueError, match="empty"):
            f(shapely.Polygon(), qp.PolygonType.HEXAGON, 1.0)


def test_merge_points_errors() -> None:
    for xy, tol in [(np.zeros(3), 1.0), (np.zeros(4), -1.0), (np.zeros(4), np.nan)]:
        with pytest.raises(ValueError, match="tolerance"):
            rs.merge_points(xy, tol)
    with pytest.raises(ValueError, match="finite"):
        rs.merge_points(np.array([0.0, np.nan]), 1.0)


# --------------------------------------------------------------------------- #
# grids and quality
# --------------------------------------------------------------------------- #


def test_resample_ignores_rounding() -> None:
    grid = qp.RectilinearGrid(nx=100, ny=10, nz=3)
    out = resample_grid(grid, 1.1, 0.25, 1 / 3)
    assert out.shape == (110, 3, 1)


def test_selection_growth_matches_dilation() -> None:
    """Same result as repeated full-grid dilations, sweep by sweep."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        domains = [rng.random((23, 31)) < 0.75 for _ in range(4)]
        ids = np.arange(4) + 1
        sel = np.zeros((23, 31), dtype=np.int32)
        sel[rng.integers(0, 23, 4), rng.integers(0, 31, 4)] = ids
        sel[5:8, 5:8] = 9  # already taken
        expected, old = sel.copy(), None
        while old is None or (old != expected).any():
            old = expected.copy()
            for k, dom in zip(ids, domains):
                grown = binary_dilation(expected == k, dom & (expected == 0))
                expected[grown] = k
        out = _grow_selections(sel, ids, domains)
        np.testing.assert_array_equal(out, expected)
        assert out.dtype == sel.dtype


def test_first_layer_centers() -> None:
    g = qp.RectilinearGrid(1, 2, 3, 0.5, 0.7, 2, 4, 5, 6, theta=20, phi=10, psi=-5)
    np.testing.assert_allclose(
        g.center_coords_2d, g.center_coords[:2, :, :, 0], atol=1e-13
    )
    np.testing.assert_allclose(
        g.non_rot_center_coords_2d, g.non_rot_center_coords[:2, :, :, 0], atol=1e-13
    )


def test_quality_does_not_depend_on_the_unit() -> None:
    rng = np.random.default_rng(0)
    for k in (3, 4):
        base = np.array([[0, 0], [2, 0], [2, 1], [0, 1]][:k], float)
        rings = base + rng.uniform(-0.2, 0.2, (50, k, 2))
        ref = qp.multipolygon_quality(rings)
        assert np.all((ref > 0) & (ref <= 1))
        for scale in (1e-9, 1e-60, 1e9):
            np.testing.assert_allclose(
                qp.multipolygon_quality(rings * scale), ref, rtol=1e-12
            )
