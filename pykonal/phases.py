"""
Later phases built from direct-wave legs. EXPERIMENTAL: checked against
TauP in 1-D models only; the interface may change.

A phase that bounces once, off the surface (PP, SS, pP, sS) or off the
core-mantle boundary (PcP, ScS), is two direct waves of one type joined at
the bounce point: one from the event, one from the station.
Each leg is a first arrival, so it comes from an ordinary traveltime field;
the bounce point is where their summed time is stationary (a saddle for PP
and SS, a minimum for the CMB reflections), found on the bounce surface.

    from pykonal.phases import trace_phase, source_field

    ev = {"P": source_field(vp, event_xyz)}      # "S" for SS, sS, ScS
    st = {"P": station_p_field}                   # e.g. from the inventory
    out = trace_phase("PP", ev, st, event_xyz, station_xyz)
    out.time, out.ray, out.bounce

Picks are told apart by their labels: for one event-station pair, a "P"
and a "PP" pick are two picks, traced two ways through the same tables.
trace_pick takes any label and routes it: first arrivals (P, Pg, Pn, S,
... as for location) to the station table directly, bounced phases here.

Each leg carries the grid's own traveltime error, so a phase's error is
about the sum of its legs'. Depth phases (pP, sS) need the event a few
nodes below the surface: their event leg is short, and a grid with the
event one node deep cannot resolve it (seconds of error).

Coordinates are pykonal spherical grid coordinates (r, theta, phi); use
transformations.geo2sph for (lat, lon, depth_km). All fields must share one
grid, and it must contain the bounce point: the surface as its top face for
surface bounces, the core-mantle boundary as its base for c-phases.
"""

import numpy as np

from . import solver as _solver
from . import fields as _fields

__all__ = ["PhaseError", "PhasePath", "source_field", "trace_phase",
           "trace_pick", "SUPPORTED"]


class PhaseError(ValueError):
    """The phase cannot be traced with these fields."""


# phase -> (event leg, station leg, bounce surface). Both legs are one wave
# type, so a phase stays within one velocity model (no joint P-S inversion)
SUPPORTED = {}
for _w in "PS":
    SUPPORTED[_w + _w] = (_w, _w, "top")                       # PP, SS
    SUPPORTED[_w.lower() + _w] = (_w, _w, "top")               # pP, sS
    SUPPORTED[_w + "c" + _w] = (_w, _w, "base")                # PcP, ScS


class PhasePath:
    """
    phase    the pick label it was traced for
    time     total traveltime (s), event to station
    bounce   (r, theta, phi) of the bounce point; None for a direct wave
    ray      (N, 3) path event -> (bounce ->) station
    legs     the paths it is joined from, in forward-time order: one for a
             direct wave; (event leg, station leg) for a bounced phase,
             meeting at the bounce point
    kind     "direct", or "saddle" / "minimum" (or "maximum"): what the
             summed leg time does at the bounce point over its surface
    """

    def __init__(self, phase, time, bounce, legs, kind, iterations=0):
        self.phase, self.time, self.bounce = phase, time, bounce
        self.legs, self.kind, self.iterations = legs, kind, iterations
        self.ray = np.vstack([legs[0]] + [leg[1:] for leg in legs[1:]])

    def __repr__(self):
        return (f"PhasePath({self.phase}, time={self.time:.3f} s, "
                f"kind={self.kind}, {len(self.ray)} points)")


def source_field(velocity, source):
    """Traveltime field from a point source (e.g. the event) in velocity."""
    s = _solver.PointSourceSolver(coord_sys=velocity.coord_sys)
    s.velocity.min_coords = velocity.min_coords
    s.velocity.node_intervals = velocity.node_intervals
    s.velocity.npts = velocity.npts
    s.velocity.values = velocity.values
    s.src_loc = np.asarray(source, dtype=float)
    s.solve()
    return s.traveltime


def _great_circle_point(a, b, frac):
    """(theta, phi) a fraction frac of the way from a to b on the sphere."""
    def xyz(t, p):
        return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p),
                         np.cos(t)])
    u, v = xyz(a[1], a[2]), xyz(b[1], b[2])
    om = np.arccos(np.clip(u @ v, -1, 1))
    if om < 1e-12:
        w = u
    else:
        w = (np.sin((1 - frac) * om) * u + np.sin(frac * om) * v) / np.sin(om)
    return np.arccos(np.clip(w[2], -1, 1)), np.arctan2(w[1], w[0])


def trace_phase(phase, event_fields, station_fields, event, station,
                guess=None, spacing=None, max_iter=30, cmb_depth_km=2891.5,
                surface_radius_km=6371.0):
    """
    Trace `phase` from `event` to `station` through two direct legs.

    event_fields, station_fields : {"P": field} or {"S": field}, traveltime
        fields from the event and from the station of the phase's wave
        type (a dict may hold both), all on one spherical grid.
    event, station : (r, theta, phi) of each.
    guess : optional (theta, phi) to start the bounce search from; by
        default the TauP bounce point in AK135 when ObsPy is installed,
        else the midpoint (or the epicentre for depth phases).
    spacing : optional point spacing (km) of the returned legs.
    cmb_depth_km, surface_radius_km : where the bounce surfaces must be
        (AK135 values); the grid's base or top has to lie within a node of
        the one the phase bounces off.
    """
    if phase not in SUPPORTED:
        raise PhaseError(
            f"{phase} is not supported; supported: {sorted(SUPPORTED)}")
    leg_ev, leg_st, where = SUPPORTED[phase]
    try:
        f_ev, f_st = event_fields[leg_ev], station_fields[leg_st]
    except KeyError as exc:
        raise PhaseError(f"{phase} needs a {exc.args[0]} field from the "
                         f"{'event' if exc.args[0] == leg_ev else 'station'}")
    if f_ev.coord_sys != "spherical":
        raise PhaseError("phases need spherical fields")
    for f in (f_st,):
        if (not np.allclose(f.min_coords, f_ev.min_coords)
                or not np.allclose(f.node_intervals, f_ev.node_intervals)
                or tuple(f.npts) != tuple(f_ev.npts)):
            raise PhaseError("event and station fields must share one grid")
    event = np.asarray(event, dtype=float)
    station = np.asarray(station, dtype=float)
    lo, hi = np.array(f_ev.min_coords), np.array(f_ev.max_coords)
    h = np.array(f_ev.node_intervals)
    r_b = hi[0] if where == "top" else lo[0]
    want = surface_radius_km - (0.0 if where == "top" else cmb_depth_km)
    if abs(r_b - want) > h[0]:
        face = "top" if where == "top" else "base"
        what = "the surface" if where == "top" else "the core-mantle boundary"
        raise PhaseError(
            f"{phase} bounces off {what} (radius {want:.1f} km), but the "
            f"grid's {face} is at radius {r_b:.1f} km; the model does not "
            f"reach it")

    def total(t, p):
        pt = np.array([r_b, t, p])
        return f_ev.value(pt) + f_st.value(pt)

    # ---- starting point
    if guess is None:
        guess = _taup_guess(phase, event, station, where)
    if guess is None:
        if phase[0].islower():                  # depth phase: epicentre
            guess = (event[1], event[2])
        else:
            guess = _great_circle_point(event, station, 0.5)
    t, p = float(guess[0]), float(guess[1])
    if p < lo[2]:                               # the grid's turn of longitude
        p += 2 * np.pi
    elif p > hi[2]:
        p -= 2 * np.pi

    # ---- stationary point of the summed time: fit a quadratic to it on a
    # 5 x 5 stencil and step to the quadratic's stationary point until the
    # step is small; the stencil starts a node apart (smoothing the
    # piecewise interpolation) and shrinks to a quarter node, for bounce
    # points where the sum bends sharply (beside the epicentre for pP)
    hk = float(h[1] * r_b)                      # node interval, km
    off = np.array([-2, -1, 0, 1, 2], dtype=float)
    U, W = (a.ravel() for a in np.meshgrid(off, off, indexing="ij"))
    kind, it, settled = None, 0, None
    for scale in (1.0, 0.5, 0.25):
        s_km = scale * hk
        X, Y = U * s_km, W * s_km
        A = np.column_stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y])
        track = []
        for _ in range(max_iter):
            it += 1
            dt = 1.0 / r_b
            dp = 1.0 / (r_b * max(np.sin(t), 1e-6))
            S = np.array([total(t + x * dt, p + y * dp) for x, y in zip(X, Y)])
            if not np.all(np.isfinite(S)):
                raise PhaseError(
                    f"{phase}: the bounce point near colatitude "
                    f"{np.degrees(t):.2f}, longitude {np.degrees(p):.2f} deg "
                    f"is outside the grid or the fields; the model is too "
                    f"small for this phase")
            c = np.linalg.lstsq(A, S, rcond=None)[0]
            H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
            try:
                step = -np.linalg.solve(H, c[1:3])
            except np.linalg.LinAlgError:
                raise PhaseError(f"{phase}: summed time is flat; no bounce "
                                 f"point")
            n = np.linalg.norm(step)
            if n > 2 * s_km:                    # trust region: the stencil
                step *= 2 * s_km / n
            t, p = t + step[0] * dt, p + step[1] * dp
            if not (lo[1] <= t <= hi[1] and lo[2] <= p <= hi[2]) and settled:
                break                           # keep the coarser answer
            if not (lo[1] <= t <= hi[1] and lo[2] <= p <= hi[2]):
                raise PhaseError(f"{phase}: the bounce point lies outside "
                                 f"the grid; the model is too small for "
                                 f"this phase")
            ev = np.linalg.eigvalsh(H)
            kind = ("minimum" if ev.min() > 0 else
                    "maximum" if ev.max() < 0 else "saddle")
            track.append((t, p))
            if n < 0.02 * s_km:
                break
        else:
            # cycling between points under the interpolation's kinks: settle
            # on their middle if they are close together
            tail = np.array(track[-6:])
            spread = np.ptp(tail[:, 0]) * r_b + \
                np.ptp(tail[:, 1]) * r_b * np.sin(t)
            if spread <= s_km:
                t, p = tail.mean(axis=0)
                settled = (t, p, kind)
                continue
            if settled is None:
                raise PhaseError(
                    f"{phase}: bounce point search did not settle; the "
                    f"summed time is too flat or uneven there")
            break                               # keep the coarser answer
        if not (lo[1] <= t <= hi[1] and lo[2] <= p <= hi[2]):
            break
        settled = (t, p, kind)
    t, p, kind = settled

    bounce = np.array([r_b, t, p])
    time = float(total(t, p))
    leg1 = f_ev.trace_ray(bounce, start=event, spacing=spacing)
    leg2 = f_st.trace_ray(bounce, start=station, spacing=spacing)
    if leg1 is None or leg2 is None:
        raise PhaseError(f"{phase}: a leg could not be traced")
    return PhasePath(phase, time, bounce, (leg1, leg2[::-1]), kind, it)


def trace_pick(label, event_fields, station_fields, event, station,
               phase_map=None, spacing=None, **kwargs):
    """
    Trace one pick by its label. A first arrival (P, Pg, Pn, S, ...: the
    labels the locator accepts, plus phase_map) is the station's table read
    at the event, with its ray; a bounced phase (SUPPORTED) goes through
    trace_phase, with kwargs. Anything else raises PhaseError. Returns a
    PhasePath either way.

    event_fields is only needed for bounced phases.
    """
    from .relocate import map_phase
    wave = map_phase(label, phase_map)
    if wave is not None:
        try:
            field = station_fields[wave]
        except KeyError:
            raise PhaseError(f"{label} needs a {wave} field from the station")
        event = np.asarray(event, dtype=float)
        time = float(field.value(event))
        if not np.isfinite(time):
            raise PhaseError(f"{label}: the event is outside the station's "
                             f"table")
        ray = field.trace_ray(event, start=np.asarray(station, dtype=float),
                              spacing=spacing)
        if ray is None:
            raise PhaseError(f"{label}: the ray could not be traced")
        # the table's source is the station: turn the ray to event -> station
        return PhasePath(label, time, None, (ray[::-1],), "direct")
    if label in SUPPORTED:
        return trace_phase(label, event_fields, station_fields, event,
                           station, spacing=spacing, **kwargs)
    raise PhaseError(f"{label} is neither a first arrival nor a supported "
                     f"bounced phase ({sorted(SUPPORTED)})")


def _taup_guess(phase, event, station, where):
    """(theta, phi) of TauP's bounce point in AK135, or None."""
    try:
        from obspy.taup import TauPyModel
    except ImportError:
        return None
    model = _taup_guess.model = getattr(_taup_guess, "model", None) \
        or TauPyModel("ak135")
    R = model.model.radius_of_planet
    a, b = event, station
    u = np.array([np.sin(a[1]) * np.cos(a[2]), np.sin(a[1]) * np.sin(a[2]),
                  np.cos(a[1])])
    v = np.array([np.sin(b[1]) * np.cos(b[2]), np.sin(b[1]) * np.sin(b[2]),
                  np.cos(b[1])])
    dist = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
    arr = model.get_pierce_points(
        source_depth_in_km=max(R - a[0], 0.0), distance_in_degree=dist,
        phase_list=[phase], receiver_depth_in_km=max(R - b[0], 0.0))
    arr = [x for x in arr if x.name == phase]
    if not arr or dist <= 0:
        return None
    pp = arr[0].pierce
    target = 0.0 if where == "top" else float(model.model.cmb_depth)
    inner = pp[(np.abs(pp["depth"] - target) < 1.0)
               & (pp["dist"] > 1e-6) & (np.degrees(pp["dist"]) < dist - 1e-6)]
    if not len(inner):
        return None
    return _great_circle_point(a, b, np.degrees(inner["dist"][0]) / dist)
