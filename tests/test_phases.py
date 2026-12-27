"""Later phases (PP, pP, PcP, ...) built from two direct legs, against TauP."""
import numpy as np
import pytest

taup = pytest.importorskip("obspy.taup")

from pykonal.fields import ScalarField3D
from pykonal.phases import PhaseError, SUPPORTED, source_field, trace_phase
from pykonal.transformations import geo2sph, geo_distance_azimuth, sph2geo

R, DD, NZ = 6371.0, 1.0, 29
# 300 km deep: three nodes below the surface. Depth phases need a few: their
# event leg is short, and one node of grid cannot carry it (on this grid an
# event one node deep gives pP 3-4 s late, most of it the grid's own error)
EVENT = (0.0, 10.0, 300.0)
STATION = (-8.0, 92.0)                                   # 82 deg away


@pytest.fixture(scope="module")
def ak135():
    return taup.TauPyModel("ak135")


def _model(m, wave, base_depth):
    lay = m.model.s_mod.v_mod.layers
    key = wave.lower()
    f = ScalarField3D(coord_sys="spherical")
    f.min_coords = (R - base_depth, np.radians(40.0), 0.0)
    f.node_intervals = (base_depth / NZ, np.radians(DD), np.radians(DD))
    f.npts = (NZ + 1, int(100 / DD) + 1, int(130 / DD) + 1)
    z = np.minimum(R - f.nodes[..., 0], m.model.cmb_depth - 1e-3)
    i = np.clip(np.searchsorted(lay["top_depth"], z, side="right") - 1, 0, len(lay) - 1)
    t, b = lay["top_depth"][i], lay["bot_depth"][i]
    w = np.where(b > t, (z - t) / np.where(b > t, b - t, 1), 0)
    f.values = lay[f"top_{key}_velocity"][i] + w * (
        lay[f"bot_{key}_velocity"][i] - lay[f"top_{key}_velocity"][i])
    return f


@pytest.fixture(scope="module")
def setup(ak135):
    V = {k: _model(ak135, k, ak135.model.cmb_depth) for k in "PS"}
    ev = geo2sph(np.array(EVENT))
    st = geo2sph(np.array([STATION[0], STATION[1], 0.0]))
    EV = {k: source_field(V[k], ev) for k in "PS"}
    ST = {k: source_field(V[k], st) for k in "PS"}
    dist = geo_distance_azimuth(EVENT[0], EVENT[1], *STATION)[1]
    return V, ev, st, EV, ST, dist


def _taup(m, phase, dist):
    a = [x for x in m.get_pierce_points(EVENT[2], dist, [phase]) if x.name == phase]
    assert len(a) == 1
    return a[0]


@pytest.mark.parametrize("phase, kind", [
    ("PP", "saddle"), ("SS", "saddle"), ("pP", "minimum"), ("sS", "minimum"),
    ("PcP", "minimum"), ("ScS", "minimum")])
def test_phase_against_taup(setup, ak135, phase, kind):
    V, ev, st, EV, ST, dist = setup
    out = trace_phase(phase, EV, ST, ev, st)
    a = _taup(ak135, phase, dist)
    # the grid's own error: direct P / S on the same grid
    direct = {w: abs(float(ST[w].value(ev)) - _taup(ak135, w, dist).time) for w in "PS"}
    legs = SUPPORTED[phase][:2]
    # a depth phase's short event leg is poorly carried on this coarse grid
    allowed = sum(direct[w] for w in legs) + (1.0 if phase[0].isupper() else 3.0)
    assert abs(out.time - a.time) < allowed
    assert out.kind == kind
    # the search found the grid's own stationary point: scan around it
    from pykonal.phases import _great_circle_point
    r_b = out.bounce[0]
    def total(tp):
        pt = np.array([r_b, tp[0], tp[1]])
        return float(EV[legs[0]].value(pt) + ST[legs[1]].value(pt))
    frac0 = float(np.argmin([np.hypot(*(np.array(_great_circle_point(ev, st, f)) - out.bounce[1:]))
                             for f in np.linspace(0, 1, 4001)])) / 4000
    line = [total(_great_circle_point(ev, st, f))
            for f in np.clip(frac0 + np.linspace(-0.02, 0.02, 161), 0, 1)]
    best = max(line) if kind == "saddle" else min(line)   # along the path
    assert abs(out.time - best) < 0.3
    # bounce point: within a node of TauP's
    target = 0.0 if SUPPORTED[phase][2] == "top" else ak135.model.cmb_depth
    pp = a.pierce
    b = pp[(np.abs(pp["depth"] - target) < 1) & (pp["dist"] > 1e-6)
           & (np.degrees(pp["dist"]) < dist - 1e-6)]
    g = sph2geo(out.bounce[None])[0]
    bd = geo_distance_azimuth(EVENT[0], EVENT[1], g[0], g[1])[1]
    assert abs(bd - np.degrees(b["dist"][0])) < DD
    # the ray: event -> bounce -> station, time growing along it
    assert np.allclose(out.ray[0], ev) and np.allclose(out.ray[-1], st)
    assert np.allclose(out.legs[0][-1], out.bounce) and np.allclose(out.legs[1][0], out.bounce)
    t1 = [EV[legs[0]].value(x) for x in out.legs[0]]
    t2 = [ST[legs[1]].value(x) for x in out.legs[1]]
    assert np.all(np.diff(t1) > -1e-3) and np.all(np.diff(t2) < 1e-3)


def test_phase_slowness_integrates_to_its_time(setup):
    """The joined ray carries the phase's time: slowness along it adds up."""
    V, ev, st, EV, ST, dist = setup
    out = trace_phase("PP", EV, ST, ev, st, spacing=10.0)
    def length_time(path, vel):
        r, t, p = path.T
        x = np.column_stack([r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)])
        seg = np.linalg.norm(np.diff(x, axis=0), axis=1)
        mid = 0.5 * (path[1:] + path[:-1])
        return np.sum(seg / np.array([vel.value(q) for q in mid]))
    tt = length_time(out.legs[0], V["P"]) + length_time(out.legs[1], V["P"])
    assert tt == pytest.approx(out.time, rel=0.01)


def test_c_phase_needs_the_core_mantle_boundary(ak135):
    V = _model(ak135, "P", 2000.0)                       # stops 891 km short
    ev = geo2sph(np.array(EVENT)); st = geo2sph(np.array([STATION[0], STATION[1], 0.0]))
    f = {"P": source_field(V, ev)}; g = {"P": source_field(V, st)}
    with pytest.raises(PhaseError, match="core-mantle boundary"):
        trace_phase("PcP", f, g, ev, st)
    trace_phase("PP", f, g, ev, st)                      # surface bounce: fine


@pytest.mark.parametrize("phase", ["PKP", "PS", "SP", "sP", "PcS", "ScP"])
def test_unsupported_phases(phase):
    with pytest.raises(PhaseError, match="not supported"):
        trace_phase(phase, {}, {}, (0, 0, 0), (0, 0, 0))


def test_missing_field():
    with pytest.raises(PhaseError, match="needs a S field"):
        trace_phase("SS", {"P": None}, {"P": None}, (0, 0, 0), (0, 0, 0))


def test_p_and_pp_picks_of_one_pair_are_traced_apart(setup, ak135):
    """Two picks, one event-station pair: told apart by label alone."""
    from pykonal.phases import trace_pick
    V, ev, st, EV, ST, dist = setup
    picks = {("XX", "S1", "P"): None, ("XX", "S1", "PP"): None,
             ("XX", "S1", "Pn"): None, ("XX", "S1", "pP"): None}
    out = {k: trace_pick(k[2], EV, ST, ev, st) for k in picks}
    p, pp = out[("XX", "S1", "P")], out[("XX", "S1", "PP")]
    assert p.kind == "direct" and p.bounce is None and len(p.legs) == 1
    assert pp.kind == "saddle" and pp.bounce is not None and len(pp.legs) == 2
    assert pp.time - p.time > 100.0                      # PP well after P
    assert out[("XX", "S1", "Pn")].time == p.time         # same table as P
    for o in out.values():                               # all event -> station
        assert np.allclose(o.ray[0], ev) and np.allclose(o.ray[-1], st)
    tp = _taup(ak135, "P", dist).time
    assert abs(p.time - tp) < 2.0


def test_trace_pick_refuses_other_labels(setup):
    from pykonal.phases import trace_pick
    V, ev, st, EV, ST, dist = setup
    for label in ("PKP", "Lg", "PS", ""):
        with pytest.raises(PhaseError):
            trace_pick(label, EV, ST, ev, st)


@pytest.mark.parametrize("label", ["PP", "pP", "PcP", "SKS"])
def test_phase_map_cannot_send_a_later_phase_to_a_first_arrival_table(label):
    from pykonal.relocate import normalize_phase_map, map_phase
    with pytest.raises(ValueError, match="later phase"):
        normalize_phase_map({label: "P"})
    assert map_phase(label) is None                      # and never by default
    assert normalize_phase_map({label: None}) == {label: None}   # excluding is fine
