"""Inputs and geometries at the edges: bad picks, searches off the grids,
models crossing the date line, sources on grid corners and faces."""
import numpy as np
import pytest

import pykonal
from pykonal import relocate as pkrel
from pykonal.fields import ScalarField3D
from pykonal.inventory import (TraveltimeInventory, ensure_traveltimes_sharded,
                               fit_requests_to_grid)
from pykonal.locate import EQLocator
from pykonal.transformations import GeoTransform

R = 6371.0


@pytest.fixture(scope="module")
def event(sph_net):
    true = sph_net.point(north_km=-6.0, east_km=-9.0, depth_km=12.0)
    return true, sph_net.arrivals(true, sigma=0.08, alpha=0.02, seed=0)


# ------------------------------------------------------------ the start
def test_location_does_not_depend_on_the_start(sph_net, relocate_sph, event):
    s = {"alpha": 0.02, "default_pick_error": 0.08,
         "auto_search_max_km": [120.0, 120.0, 40.0]}
    _true, arrivals = event
    hyp = [relocate_sph(arrivals, s, anchor_km=a, posterior=False).hypocenter
           for a in ((-6.0, -9.0, 12.0), (30.0, 25.0, 5.0), (-60.0, 50.0, 30.0))]
    for h in hyp[1:]:
        assert np.linalg.norm(sph_net.offset_km(hyp[0], h)) < 0.1


def test_exact_picks_are_located_without_bias(sph_net, relocate_sph):
    """Variances evaluated at the trial point favour shorter traveltimes."""
    for n, e, d in ((5.0, 8.0, 10.0), (-30.0, 20.0, 25.0), (20.0, -35.0, 6.0)):
        true = sph_net.point(north_km=n, east_km=e, depth_km=d)
        r = relocate_sph(sph_net.arrivals(true, sigma=0.0), {"alpha": 0.05},
                         posterior=False)
        assert np.linalg.norm(sph_net.offset_km(true, r.hypocenter)) < 0.05


# ------------------------------------------------------------ bad input
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_pick_time_is_ignored(sph_net, relocate_sph, event, bad):
    true, arrivals = event
    key = ("XX", "S0", "P")
    r = relocate_sph({**arrivals, key: bad})
    assert key not in r.solve_keys
    assert np.linalg.norm(sph_net.offset_km(true, r.hypocenter)) < 6.0
    assert r.posterior is not None
    assert any("no valid time" in t for lvl, t in r.messages if lvl == "warning")


@pytest.mark.parametrize("bad", [np.nan, 0.0, -1.0])
def test_an_invalid_pick_error_becomes_the_default(sph_net, event, bad):
    _true, arrivals = event
    T, key = sph_net.extra["T"], ("XX", "S0", "P")
    lat, lon, _ = T.grid_to_geo(sph_net.centre)

    def run(err):
        with EQLocator(sph_net.path) as loc:
            loc.locate_seed = 1
            return pkrel.relocate(loc, T, arrivals, {**{k: 0.05 for k in arrivals}, key: err},
                                  sph_net.stations, (lat, lon, 10.0, 100.0),
                                  {"default_pick_error": 0.07}, posterior=False).hypocenter
    assert np.allclose(run(bad), run(0.07), atol=1e-12)


def test_non_finite_start_is_an_error(relocate_sph, event):
    with pytest.raises(pkrel.RelocationError, match="not finite"):
        relocate_sph(event[1], anchor_km=(0.0, 0.0, np.nan))


# ------------------------------------------------------- off the grids
def test_a_read_box_off_the_grid_has_no_values(sph_net):
    f = sph_net.fields[("XX", "S0", "P")]
    lo, hi = np.array(f.min_coords), np.array(f.max_coords)
    with TraveltimeInventory(sph_net.path) as inv:
        for ax in range(3):
            for side in (-1, 1):
                off = np.zeros(3)
                off[ax] = side * 2.0 * (hi - lo)[ax]
                sub = inv.read("XX/S0/P", min_coords=lo + off, max_coords=hi + off)
                assert np.all(sub.npts >= 2)
                assert np.isnan(sub.value(0.5 * (lo + hi) + off))


@pytest.mark.parametrize("depth", [-20.0, 80.0])
def test_a_fixed_depth_off_the_grid_is_an_error(relocate_sph, event, depth):
    with pytest.raises(pkrel.RelocationError, match="outside the traveltime grids"):
        relocate_sph(event[1], fixed_depth=depth)


def test_a_start_far_outside_the_model_is_an_error(relocate_sph, event):
    with pytest.raises(pkrel.RelocationError, match="outside the traveltime grids"):
        relocate_sph(event[1], anchor_km=(700.0, 0.0, 10.0))


def test_grids_already_held_in_full_are_not_read_again(sph_net, event):
    """Depth is loaded to the grids' ends; going past them needs no new read."""
    _true, arrivals = event
    f = sph_net.fields[("XX", "S0", "P")]
    lo, hi = np.array(f.min_coords), np.array(f.max_coords)
    mid, quarter = 0.5 * (lo + hi), 0.25 * (hi - lo)
    with EQLocator(sph_net.path) as loc:
        loc.add_arrivals(arrivals)

        def reread(a, b):
            before = loc.traveltimes
            loc.read_traveltimes(min_coords=np.array(a), max_coords=np.array(b))
            return loc.traveltimes is not before
        a, b = mid - quarter, mid + quarter
        a[0], b[0] = lo[0], hi[0]
        assert reread(a, b)
        assert not reread([lo[0] - 30.0, *a[1:]], [hi[0] + 30.0, *b[1:]])
        assert reread(a, [b[0], b[1] + 0.5 * quarter[1], b[2]])
    # a depth range inside the grids is not everything they hold
    with EQLocator(sph_net.path) as loc:
        loc.add_arrivals(arrivals)
        loc.read_traveltimes(min_coords=mid - quarter, max_coords=mid + quarter)
        before = loc.traveltimes
        loc.read_traveltimes(min_coords=mid - quarter,
                             max_coords=mid + quarter * np.array([1.5, 1, 1]))
        assert loc.traveltimes is not before


# ------------------------------------------------------------ date line
def _dateline_setup(tmp_path, lon_centre):
    """Model 2 deg wide about lon_centre, longitude axis stored upwards from
    its west edge (so past pi when it crosses 180)."""
    T, h = GeoTransform(), 1.0
    f = ScalarField3D(coord_sys="spherical")
    f.min_coords = [R - 40.0, T.geo_to_grid(-30.0 + h, 0, 0)[1], np.radians(lon_centre - h)]
    f.node_intervals = [2.0, np.radians(2 * h) / 40, np.radians(2 * h) / 40]
    f.npts = [21, 41, 41]
    f.values = np.broadcast_to((5 + 0.05 * np.linspace(40, 0, 21))[:, None, None],
                               (21, 41, 41)).copy()
    vp = str(tmp_path / "vp.h5")
    f.to_hdf(vp, overwrite=True)

    def lon(x):
        return (lon_centre + x + 180.0) % 360.0 - 180.0
    sta = {("XX", f"S{i}"): (-30.0 + a, lon(b), 0.0) for i, (a, b) in enumerate(
        [(.5, .5), (.5, -.5), (-.5, .5), (-.5, -.5), (.1, .15), (-.1, -.2)])}
    req = {k + ("P",): T.geo_to_grid(v[0], v[1], 0.0) for k, v in sta.items()}
    rep = ensure_traveltimes_sharded(str(tmp_path / "tt"),
                                     fit_requests_to_grid(req, {"P": vp}),
                                     {"P": vp}, max_dist=150.0, nproc=1)
    return T, sta, rep, lon


@pytest.mark.parametrize("ev_lon", [-0.3, 0.3])
def test_events_and_stations_on_both_sides_of_the_date_line(tmp_path, ev_lon):
    T, sta, rep, lon = _dateline_setup(tmp_path, 180.0)
    assert len(rep["computed"]) == 6
    true = T.geo_to_grid(-30.1, lon(ev_lon), 12.0)
    with TraveltimeInventory(rep["master"]) as inv:
        fields = {k: inv.read("/".join(k)) for k in rep["computed"]}
    arr = {k: float(f.value(true)) for k, f in fields.items()}
    assert np.all(np.isfinite(list(arr.values())))
    with EQLocator(rep["master"]) as loc:
        loc.locate_seed = 1
        r = pkrel.relocate(loc, T, arr, {k: 0.05 for k in arr}, sta,
                           (-30.0, lon(-0.1), 10.0, 0.0),
                           {"auto_search_max_km": [80.0, 80.0, 40.0]})
    assert r.quality["nobs"] == 6
    assert r.latitude == pytest.approx(-30.1, abs=1e-3)
    assert (r.longitude - lon(ev_lon) + 180) % 360 - 180 == pytest.approx(0, abs=1e-3)
    # a ray to an event given on the other turn of longitude
    key = ("XX", "S0", "P")
    src = T.geo_to_grid(*sta[key[:2]])
    ray = fields[key].trace_ray(true, start=src, spacing=1.0)
    assert np.all(np.abs(np.diff(ray[:, 2])) < 0.01)


# ------------------------------------------------------------- sources
def test_source_at_the_cartesian_origin():
    n = (21, 21, 11)
    s = pykonal.solver.PointSourceSolver(coord_sys="cartesian")
    s.velocity.min_coords, s.velocity.node_intervals = (0, 0, 0), (1, 1, 1)
    s.velocity.npts, s.velocity.values = n, np.full(n, 6.0)
    s.src_loc = np.zeros(3)
    s.solve()
    d = np.linalg.norm(s.traveltime.nodes, axis=-1)
    assert np.abs(s.traveltime.values - d / 6.0).max() < 0.06


def test_west_edge_source_does_not_see_the_east_edge_velocity():
    def solve(v, west, n_phi):
        s = pykonal.solver.PointSourceSolver(coord_sys="spherical")
        s.velocity.min_coords = (R - 20.0, 2.08, west)
        s.velocity.node_intervals = (2.0, 7e-4, 7e-4)
        s.velocity.npts = (11, 31, n_phi)
        s.velocity.values = np.broadcast_to(v, (11, 31, n_phi)).copy()
        s.src_loc = np.array([R, 2.08 + 15 * 7e-4, 1.7])
        s.solve()
        return s.traveltime.values
    v = np.linspace(4.0, 12.0, 31)
    edge = solve(v, 1.7, 31)
    wider = solve(np.r_[np.full(10, 4.0), v], 1.7 - 10 * 7e-4, 41)[:, :, 10:]
    assert np.abs(edge - wider).max() < 0.02
