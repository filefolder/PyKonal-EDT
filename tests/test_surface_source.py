"""
Sources on a grid face: every surface station.

Half the near-field grid around such a source lies outside the model. Its
nodes used to get no velocity, so the far-field nodes on the face itself
were never seeded and were filled from the row below: at the station the
traveltime was about one node's worth instead of 0, and rays stopped about
one node short. Rays that approached the face also stepped out of the grid
and stopped early.
"""
import numpy as np
import pytest

import pykonal
from pykonal.transformations import sph2xyz

V = 6.0
R = 6371.0


def _cartesian(src, node=1.5, n=(41, 41, 21)):
    s = pykonal.solver.PointSourceSolver(coord_sys="cartesian")
    s.velocity.min_coords = (0.0, 0.0, 0.0)
    s.velocity.node_intervals = (node, node, node)
    s.velocity.npts = n
    s.velocity.values = np.full(n, V)
    s.src_loc = np.asarray(src, float)
    s.solve()
    return s


def _cartesian_errors(s):
    tt = s.traveltime
    X, Y, Z = np.meshgrid(*[np.arange(k) * d for k, d in zip(tt.npts, tt.node_intervals)],
                          indexing="ij")
    D = np.sqrt((X - s.src_loc[0]) ** 2 + (Y - s.src_loc[1]) ** 2 + (Z - s.src_loc[2]) ** 2)
    return tt.values - D / V, D


def _spherical(depth_km):
    n = (21, 41, 41)
    half = np.radians(0.6)
    th0, ph0 = np.radians(120.0), np.radians(121.0)
    s = pykonal.solver.PointSourceSolver(coord_sys="spherical")
    s.velocity.min_coords = (R - 40.0, th0 - half, ph0 - half)
    s.velocity.node_intervals = (2.0, 2 * half / 40, 2 * half / 40)
    s.velocity.npts = n
    s.velocity.values = np.full(n, V)
    s.src_loc = np.array([R - depth_km, th0 + 0.0013, ph0 - 0.0021])
    s.solve()
    D = np.linalg.norm(sph2xyz(s.traveltime.nodes)
                       - sph2xyz(s.src_loc[None, None, None, :])[0, 0, 0], axis=-1)
    return s, s.traveltime.values - D / V, D


def test_surface_source_is_as_accurate_as_a_buried_one():
    e_top, d_top = _cartesian_errors(_cartesian([30.3, 29.6, 0.0]))
    e_bur, d_bur = _cartesian_errors(_cartesian([30.3, 29.6, 6.0]))
    near = np.abs(e_top[d_top < 3.0]).max()
    assert near < 0.06, near                    # was 0.43 s
    assert near <= np.abs(e_bur[d_bur < 3.0]).max() + 0.01


@pytest.mark.parametrize("depth", [0.0, 6.0])
def test_traveltime_at_a_source_on_a_node_is_zero(depth):
    # the node at the source lies inside the near field's first radius, so
    # nothing seeded it (it came out 0.39 s)
    s = _cartesian([30.0, 30.0, depth])
    assert s.traveltime.value(np.array([30.0, 30.0, depth])) == pytest.approx(0.0, abs=1e-6)
    e, d = _cartesian_errors(s)
    assert np.abs(e[d < 3.0]).max() < 0.06


def test_spherical_surface_station_near_field():
    _s, e, d = _spherical(0.0)
    _b, eb, db = _spherical(6.0)
    near = np.abs(e[d < 5.0]).max()
    assert near < 0.03, near                    # was 0.49 s
    assert np.abs(e[d >= 5.0]).max() <= np.abs(eb[db >= 5.0]).max() + 0.01


@pytest.mark.parametrize("node", [0.75, 1.5, 3.0])
def test_rays_reach_a_surface_station(node):
    rng = np.random.default_rng(1)
    n = (int(60 / node) + 1, int(60 / node) + 1, int(30 / node) + 1)
    s = _cartesian([30.3, 29.6, 0.0], node=node, n=n)
    lo = np.zeros(3)
    hi = (np.asarray(n) - 1) * node
    for _ in range(12):
        ev = np.array([rng.uniform(3, 57), rng.uniform(3, 57), rng.uniform(2, 28)])
        ray = s.traveltime.trace_ray(ev)
        assert ray is not None
        assert np.linalg.norm(ray[0] - s.src_loc) < 0.6 * node    # was ~1 node
        assert np.all(ray >= lo - 1e-9) and np.all(ray <= hi + 1e-9)
        assert np.allclose(ray[-1], ev)
        full = s.trace_ray(ev)                   # PointSourceSolver: exact ends, even steps
        assert np.array_equal(full[0], s.src_loc) and np.array_equal(full[-1], ev)
        d = np.linalg.norm(np.diff(full, axis=0), axis=1)
        assert np.allclose(d, d[0], rtol=1e-6) and d[0] <= s.traveltime.step_size + 1e-9


def test_spherical_rays_reach_a_surface_station():
    s, _e, _d = _spherical(0.0)
    rng = np.random.default_rng(2)
    src = sph2xyz(s.src_loc[None, None, None, :])[0, 0, 0]
    for _ in range(10):
        lo, hi = s.traveltime.min_coords, s.traveltime.max_coords
        ev = np.array([R - rng.uniform(3, 35),
                       lo[1] + rng.uniform(0.1, 0.9) * (hi[1] - lo[1]),
                       lo[2] + rng.uniform(0.1, 0.9) * (hi[2] - lo[2])])
        ray = s.traveltime.trace_ray(ev)
        gap = np.linalg.norm(sph2xyz(ray[0][None, None, None, :])[0, 0, 0] - src)
        # half a horizontal node (3.3 km here); the original stopped 2.2 km short
        assert gap < 0.5 * R * s.traveltime.node_intervals[1], gap
        assert np.all(ray[:, 0] <= R + 1e-9)


@pytest.mark.parametrize("coord_sys", ["cartesian", "spherical"])
def test_ray_steps_are_even_with_no_pile_up(coord_sys):
    """Clamped against the surface beside the station, steps used to keep
    shrinking towards zero while the traveltime crept down: dozens of
    near-zero steps per ray, counted as path that is not there."""
    rng = np.random.default_rng(3)
    if coord_sys == "cartesian":
        s = _cartesian([30.3, 29.6, 0.0])
        to_km = lambda r: r
        events = [np.array([rng.uniform(3, 57), rng.uniform(3, 57), rng.uniform(1, 28)])
                  for _ in range(20)]
    else:
        s, _e, _d = _spherical(0.0)
        to_km = lambda r: sph2xyz(r[:, None, None, :])[:, 0, 0]
        lo, hi = s.traveltime.min_coords, s.traveltime.max_coords
        events = [np.array([R - rng.uniform(1, 35),
                            lo[1] + rng.uniform(0.1, 0.9) * (hi[1] - lo[1]),
                            lo[2] + rng.uniform(0.1, 0.9) * (hi[2] - lo[2])])
                  for _ in range(20)]
    step = s.traveltime.step_size
    for ev in events:
        d = np.linalg.norm(np.diff(to_km(s.traveltime.trace_ray(ev)), axis=0), axis=1)
        assert d.min() >= 0.1 * step - 1e-9, d.min()
        assert d.max() <= step * 1.01, d.max()


def test_resample_path_straight_line_is_exact():
    from pykonal.fields import resample_path
    line = np.linspace([0.0, 0.0, 0.0], [10.0, 0.0, 0.0], 7)
    line[2:5, 1] = 1e-12                         # collinear, unevenly spaced input
    out = resample_path(np.vstack([line[:3], line[3:]]), "cartesian", 1.0)
    assert len(out) == 11
    assert np.allclose(out[:, 0], np.arange(11.0)) and np.allclose(out[:, 1:], 0)


def test_resample_path_keeps_ends_and_spherical_branch():
    from pykonal.fields import resample_path
    # a path whose phi lies beyond pi (grids may store [0, 2 pi))
    path = np.array([[R, 1.5, 3.20], [R - 5.0, 1.501, 3.205], [R - 12.0, 1.503, 3.21]])
    out = resample_path(path, "spherical", 0.5)
    assert np.array_equal(out[0], path[0]) and np.array_equal(out[-1], path[-1])
    assert np.all(out[:, 2] > 3.19)              # not wrapped to negative phi
    xyz = sph2xyz(out[:, None, None, :])[:, 0, 0]
    d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    assert np.allclose(d, d[0], rtol=1e-6) and d[0] <= 0.5 + 1e-9


def test_trace_ray_options_on_a_grid_without_a_solver():
    """What pyvorotomo does: a traveltime grid read from an inventory, with
    the station position passed in."""
    s = _cartesian([30.3, 29.6, 0.0])
    tt = s.traveltime
    ev = np.array([8.0, 50.0, 17.0])
    raw = tt.trace_ray(ev)
    assert not np.allclose(raw[0], s.src_loc)    # unchanged without the options
    r = tt.trace_ray(ev, start=s.src_loc, spacing=0.5)
    assert np.array_equal(r[0], s.src_loc) and np.array_equal(r[-1], ev)
    d = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert np.allclose(d, d[0], rtol=1e-6) and d[0] <= 0.5
    assert np.allclose(tt.trace_ray(ev, start=s.src_loc)[1:], raw)
