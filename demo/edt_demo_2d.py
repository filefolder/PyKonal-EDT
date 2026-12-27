#!/usr/bin/env python3
"""
Interactive 2-D demonstration of PyKonal-EDT.

A vertical slice through a layered crust: stations along the surface, one
synthetic earthquake, the fast-marching rays from it, and the EDT
probability cloud the locator computes from the picks. Sliders change the
data, the locator's assumptions and the model; the picture updates.

Everything is computed by the real code: FMM traveltime grids
(pykonal.solver.PointSourceSolver), the EDT likelihood and search
(pykonal.locate.EQLocator.locate) and the posterior sampler
(EQLocator.sample_posterior). The slice is a cartesian grid three nodes
thick, with stations and events on its centre plane.

    python examples/edt_demo_2d.py                     # interactive window
    python examples/edt_demo_2d.py --save demo.png     # one picture, no window
    python examples/edt_demo_2d.py --set event_x=30 --set pick_noise=0.3

Interaction
    click in the section    move the earthquake there
    click a station         switch it on or off
    "edit station" slider   choose a station; the three sliders under it set
                            that station's pick offset, pick noise and
                            assumed error (reset puts it back on the
                            global values)
    drag a pick-error bar   add that much to the station's pick (its pick
                            offset); the bar stays where dropped and the
                            event is relocated on release
    locator grid            set its horizontal and vertical node spacing,
                            then press "rebuild grids". The synthetic picks
                            always come from a fine reference grid, so a
                            coarse locator grid shows its real effect.
    other sliders           see the panel; anything else is in CONFIG below

What to look at
    the shaded cloud        the EDT likelihood over the slice (exact, not
                            sampled); the solid and dashed contours enclose
                            68% and 95% of it
    the white ellipse       the 68% region the locator reports (posterior
                            covariance about the solution), as a driver
                            would publish it
    star / circle           true hypocenter / reported hypocenter
    station colours         green: global errors; orange: its own noise or
                            assumed error; red: a pick offset (outlier)
                            applied; white: switched off
    pick-error panel        bars: observed - predicted at the TRUE
                            hypocenter and origin time, in the locator's
                            model: the noise, offset, model error and grid
                            error in each pick (green: late, red: early).
                            dots: residuals at the reported hypocenter,
                            what is left after the solution absorbs part

Things to try
    - switch off stations on one side: the cloud stretches away from them
    - move the event below the network edge, or deep: depth smears out
    - raise "pick noise" but not "assumed error": the cloud stays tight but
      misses the star (overconfident). Raise both: honest and wide.
    - add "model error": the data come from the true model, the locator
      uses a faster or slower one. The cloud shifts (bias) without growing;
      only alpha (error proportional to traveltime) widens it to match.
    - give one station a pick offset (an outlier): EDT shrugs off one bad
      pick; its dot stays out with the bar. Small offsets are absorbed by
      the solution instead (the dot stays near zero), and with only a few
      stations even large ones are.
    - give one station a large pick noise but leave its assumed error
      small: one overconfident station drags the solution.
    - set the locator grid to 5 km horizontally and 1 km vertically: the
      event comes out ~2 km too shallow. A 3 km grid in both directions is
      far more accurate than that.
"""
import argparse
import math
import os
import sys
import tempfile
import warnings

import numpy as np



def _import_pykonal():
    """
    Import pykonal, preferring the installed package.

    Only if that fails, try a source checkout next to or above this script,
    and only one that has been built (python setup.py build_ext --inplace):
    an unbuilt checkout would shadow a working installation.
    """
    import glob
    import importlib

    def _forget():
        for name in [m for m in sys.modules if m == "pykonal" or m.startswith("pykonal.")]:
            del sys.modules[name]

    def _built(pkg):
        return bool(glob.glob(os.path.join(pkg, "solver*.so"))
                    + glob.glob(os.path.join(pkg, "solver*.pyd")))

    try:
        importlib.import_module("pykonal.solver")
        return importlib.import_module("pykonal")
    except ImportError as exc:
        first_error = exc
        _forget()

    # An unbuilt source checkout on the path (the current directory under
    # IPython or python -m, or PYTHONPATH) shadows an installed pykonal:
    # drop such entries and try again.
    unbuilt = [e for e in sys.path
               if os.path.isfile(os.path.join(e or os.getcwd(), "pykonal", "__init__.py"))
               and not _built(os.path.join(e or os.getcwd(), "pykonal"))]
    if unbuilt:
        saved = list(sys.path)
        sys.path[:] = [e for e in sys.path if e not in unbuilt]
        try:
            importlib.import_module("pykonal.solver")
            return importlib.import_module("pykonal")
        except ImportError:
            sys.path[:] = saved
            _forget()

    here = os.path.dirname(os.path.abspath(__file__))
    for root in (here, os.path.dirname(here)):
        pkg = os.path.join(root, "pykonal")
        if _built(pkg):
            sys.path.insert(0, root)
            try:
                return importlib.import_module("pykonal")
            except ImportError:
                sys.path.remove(root)
                _forget()
    sys.exit(
        f"cannot import pykonal ({first_error}).\n"
        "Install it (pip install -e . in the repository), or build a "
        "checkout in place (python setup.py build_ext --inplace) and run "
        "this script from inside it.")


pykonal = _import_pykonal()
from pykonal import sizing                             # noqa: E402
from pykonal.inventory import TraveltimeInventory      # noqa: E402
from pykonal.locate import EQLocator                   # noqa: E402

# =========================================================================
# CONFIG: edit freely, or override on the command line with --set key=value
# =========================================================================
CONFIG = dict(
    # section geometry (km)
    width=120.0,               # x extent
    depth=45.0,                # z extent
    node_x=1.5,                # locator's FMM grid: horizontal node spacing
    node_z=1.5,                # locator's FMM grid: vertical node spacing
    reference_node=0.25,       # grid the synthetic data and rays come from

    # velocity model: layers of (top depth km, Vp at top km/s, gradient 1/s)
    layers=[(0.0, 5.6, 0.03), (18.0, 6.4, 0.02), (32.0, 7.9, 0.005)],
    # optional rectangular anomaly in the TRUE model only (the locator
    # never sees it): x0, x1, z0, z1 in km and dv in km/s; None for none
    anomaly=None,              # e.g. (40, 70, 5, 15, -0.8)

    # stations: x positions (km) on the surface
    stations=[8.0, 22.0, 37.0, 52.0, 68.0, 84.0, 99.0, 113.0],

    # the earthquake
    event_x=58.0,
    event_z=14.0,
    origin_time=10.0,

    # data
    pick_noise=0.1,            # s, Gaussian pick noise added to the data
    noise_seed=1,

    # per-station settings, by station index; stations not listed use the
    # global values. e.g. station_offset={3: 2.0} is a 2 s outlier at S3
    station_offset={},         # s added to that station's pick
    station_noise={},          # s, that station's pick noise
    station_error={},          # s, the error the locator assumes for it

    # locator assumptions
    assumed_error=0.1,         # s, pick error the locator assumes
    alpha=0.02,                # traveltime-proportional error (EDT alpha)
    model_error=0.0,           # %, locating model speed relative to truth

    # display
    confidence=68.27,          # level of the reported ellipse
    show_rays=True,
    show_grid=True,
    show_samples=False,
    show_cloud=True,
    cloud_step=0.5,            # km, resolution of the likelihood image
)

# =========================================================================


def _velocity(cfg, dx, dz, scale=1.0, with_anomaly=True):
    """Velocity on an FMM grid (nx, 3, nz) covering the section, and the
    node axes. The model is sampled at the nodes, so a coarse grid also
    blurs where the layer boundaries are."""
    nx = int(math.ceil(cfg["width"] / dx - 1e-9)) + 1
    nz = int(math.ceil(cfg["depth"] / dz - 1e-9)) + 1
    x = np.arange(nx) * dx
    z = np.arange(nz) * dz
    vz = np.empty(nz)
    layers = sorted(cfg["layers"])
    for i, (top, v0, grad) in enumerate(layers):
        bot = layers[i + 1][0] if i + 1 < len(layers) else np.inf
        m = (z >= top) & (z < bot)
        vz[m] = v0 + grad * (z[m] - top)
    v = np.broadcast_to(vz[None, :], (nx, nz)).copy()
    if with_anomaly and cfg.get("anomaly"):
        x0, x1, z0, z1, dv = cfg["anomaly"]
        v[np.ix_((x >= x0) & (x <= x1), (z >= z0) & (z <= z1))] += dv
    v *= scale
    return x, z, np.repeat(v[:, None, :], 3, axis=1)


class Section:
    """Traveltime grids for every station in one velocity model and grid."""

    def __init__(self, cfg, scale, with_anomaly, workdir, dx, dz):
        self.dx, self.dz = dx, dz
        self.x, self.z, self.v = _velocity(cfg, dx, dz, scale, with_anomaly)
        self.fields = []
        tag = f"{scale:.4f}_{int(with_anomaly)}_{dx:g}_{dz:g}"
        self.path = os.path.join(workdir, f"tt_{tag}.h5")
        with TraveltimeInventory(self.path, mode="w") as inv:
            for i, sx in enumerate(cfg["stations"]):
                s = pykonal.solver.PointSourceSolver(coord_sys="cartesian")
                s.velocity.min_coords = (0.0, -dx, 0.0)
                s.velocity.node_intervals = (dx, dx, dz)
                s.velocity.npts = self.v.shape
                s.velocity.values = self.v
                s.src_loc = np.array([sx, 0.0, 0.0])
                s.solve()
                self.fields.append(s.traveltime)
                inv.add(s.traveltime, f"XX/S{i:02d}/P",
                        station_coords=s.src_loc, max_dist=None)


def station_value(cfg, what, i):
    """A station's pick offset, pick noise or assumed error (s)."""
    table, default = {"offset": ("station_offset", 0.0),
                      "noise": ("station_noise", cfg["pick_noise"]),
                      "error": ("station_error", cfg["assumed_error"])}[what]
    return float(cfg[table].get(i, default))


def station_colour(cfg, i, on):
    if not on:
        return "w"
    if abs(station_value(cfg, "offset", i)) > 0:
        return STATION_OFFSET
    if i in cfg["station_noise"] or i in cfg["station_error"]:
        return STATION_OWN
    return STATION_DEFAULT


STATION_DEFAULT, STATION_OWN, STATION_OFFSET = "#1a9850", "#fd8d3c", "#d73027"
LATE_COLOUR, EARLY_COLOUR = "#1a9850", "#d73027"    # pick-error bars, by sign


class Demo:
    def __init__(self, cfg):
        self.cfg = cfg
        self.workdir = tempfile.mkdtemp(prefix="edt_demo_")
        self.active = [True] * len(cfg["stations"])
        self.selected = 0          # station the per-station sliders edit
        self._sections = {}
        # the "real Earth": true model (with any anomaly) on a fine grid;
        # the synthetic picks and the rays come from here
        ref = cfg["reference_node"]
        self.truth = self.section(0.0, True, ref, ref)

    def section(self, model_error_pct, with_anomaly, dx, dz):
        key = (round(model_error_pct, 3), with_anomaly, float(dx), float(dz))
        if key not in self._sections:
            self._sections[key] = Section(self.cfg, 1.0 + model_error_pct / 100.0,
                                          with_anomaly, self.workdir, dx, dz)
        return self._sections[key]

    def locator_section(self):
        """The locator's grids: its model (no anomaly, scaled by the model
        error) on its own node spacing."""
        c = self.cfg
        return self.section(c["model_error"], False, c["node_x"], c["node_z"])

    # ------------------------------------------------------------ compute
    def compute(self):
        c = self.cfg
        ev = np.array([c["event_x"], 0.0, c["event_z"]])
        used = [i for i, on in enumerate(self.active) if on]
        rng = np.random.default_rng(int(c["noise_seed"]))
        noise = rng.normal(size=len(c["stations"]))

        arrivals, errors = {}, {}
        for i in used:
            t = float(self.truth.fields[i].value(ev))
            key = ("XX", f"S{i:02d}", "P")
            arrivals[key] = (c["origin_time"] + t
                             + station_value(c, "noise", i) * noise[i]
                             + station_value(c, "offset", i))
            errors[key] = station_value(c, "error", i)

        # the error in each pick as the locator sees it at the true
        # hypocenter and origin time: noise + offset + model and grid error
        grid = self.locator_section()
        pick_error = {("XX", f"S{i:02d}", "P"):
                      arrivals[("XX", f"S{i:02d}", "P")]
                      - c["origin_time"] - float(grid.fields[i].value(ev))
                      for i in used}
        out = dict(event=ev, used=used, arrivals=arrivals, rays={}, ok=False,
                   grid=grid, pick_error=pick_error)
        for i in used:
            # start exactly at the station (the trace itself stops within
            # about half a node of it)
            out["rays"][i] = self.truth.fields[i].trace_ray(
                ev, start=np.array([c["stations"][i], 0.0, 0.0]))

        if len(used) < 3:
            out["message"] = "switch on at least 3 stations"
            return out

        loc_model = self.locator_section()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with EQLocator(loc_model.path, coord_sys="cartesian") as L:
                L.add_arrivals(arrivals)
                L.pick_errors = errors
                L.alpha = c["alpha"]
                L.locate_seed = 0
                L.read_traveltimes()

                # likelihood image over the slice
                step = c["cloud_step"]
                xs = np.arange(0.0, c["width"] + 1e-9, step)
                zs = np.arange(0.0, c["depth"] + 1e-9, step)
                XX, ZZ = np.meshgrid(xs, zs)
                pts = np.ascontiguousarray(
                    np.c_[XX.ravel(), np.zeros(XX.size), ZZ.ravel()])
                ll = L.edt_many(pts)[0].reshape(XX.shape)
                ll[~np.isfinite(ll)] = -np.inf

                # the search, over the whole section (y pinned to the plane)
                w, d = c["width"], c["depth"]
                bounds = np.array([[0.0, 0.0, 0.0, -1e3], [w, 0.0, d, 1e3]])
                sol = L.locate(np.array([w / 2, 0.0, d / 3, c["origin_time"]]),
                               np.array([w / 2, 0.0, d / 2, 30.0]),
                               c["alpha"], "edt", bounds=bounds)

                # the reported uncertainty: posterior sampled around the
                # solution in a box sized from the linearised covariance,
                # as the drivers do
                sig, _info = sizing.linearised_sigma(L, sol[:3], "cartesian")
                if sig is None:
                    half = np.array([w / 4, 0.01, d / 3])
                else:
                    s3 = np.asarray(sig, float)
                    half = np.clip(sizing.EDT_WIDTH_FACTOR * 4.0 * s3,
                                   [1.0, 0.0, 1.0], [w / 2, 0.0, d])
                    half[1] = 0.01
                post = L.sample_posterior(sol[:3], half, nsamples=1024,
                                          ess_target=200, max_nsamples=32768,
                                          nscatter=400, seed=1)
                res = L.residuals(sol)

                # zoom window: around the solution, the truth and the
                # reported ellipse; likelihood re-evaluated finely inside it
                sd = np.sqrt(np.diag(post["covariance_km"]))[[0, 2]]
                zhalf = max(3.0 * sizing.chi_scale(c["confidence"], 2) * float(sd.max()),
                            1.3 * abs(sol[0] - ev[0]), 1.3 * abs(sol[2] - ev[2]), 2.0)
                zc = ((sol[0] + ev[0]) / 2, (sol[2] + ev[2]) / 2)
                zx = np.linspace(max(zc[0] - zhalf, 0.0), min(zc[0] + zhalf, w), 161)
                zz = np.linspace(max(zc[1] - zhalf, 0.0), min(zc[1] + zhalf, d), 161)
                QX, QZ = np.meshgrid(zx, zz)
                zpts = np.ascontiguousarray(
                    np.c_[QX.ravel(), np.zeros(QX.size), QZ.ravel()])
                zll = L.edt_many(zpts)[0].reshape(QX.shape)
                zll[~np.isfinite(zll)] = -np.inf

        # 68% / 95% highest-density regions, as log-likelihood thresholds so
        # the same levels apply to both grids. From the fine grid when it
        # holds essentially all the mass, else from the coarse one.
        llmax = max(ll.max(), zll.max())

        def thresholds(grid, cell):
            dens = np.exp(grid - llmax).ravel()
            mass = dens * cell
            order = np.argsort(dens)[::-1]
            cum = np.cumsum(mass[order]) / mass.sum()
            return [float(grid.ravel()[order][min(np.searchsorted(cum, q),
                                                   cum.size - 1)])
                    for q in (0.99, 0.95, 0.68)]

        coarse_cell = step * step
        fine_cell = (zx[1] - zx[0]) * (zz[1] - zz[0])
        inside = ((XX >= zx[0]) & (XX <= zx[-1]) & (ZZ >= zz[0]) & (ZZ <= zz[-1]))
        dens = np.exp(ll - llmax)
        frac_inside = dens[inside].sum() / max(dens.sum(), 1e-300)
        levels = (thresholds(zll, fine_cell) if frac_inside > 0.99
                  else thresholds(ll, coarse_cell))
        out.update(ok=True, xs=xs, zs=zs, ll=ll, zxs=zx, zzs=zz, zll=zll,
                   llmax=llmax, ll_mask=levels[0], ll_levels=levels[1:],
                   zoom=(zc, zhalf), sol=sol,
                   post=post, residuals=res, half=half)
        return out


# ------------------------------------------------------------------ drawing
CLOUD_CMAP = "YlOrRd"
RAY_COLOUR = "#2166ac"
HDR_COLOUR = "#b2182b"


def _ellipse(post, sol, level, **kw):
    """The reported x-depth confidence ellipse (2 degrees of freedom)."""
    from matplotlib.patches import Ellipse
    cov = post["covariance_km"][np.ix_([0, 2], [0, 2])]
    vals, vecs = np.linalg.eigh(cov)
    k = sizing.chi_scale(level, 2)
    ang = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    return Ellipse((sol[0], sol[2]), 2 * k * math.sqrt(max(vals[1], 0)),
                   2 * k * math.sqrt(max(vals[0], 0)), angle=ang, fill=False, **kw)


def _draw_cloud(ax, demo, r, zoom=False):
    """Likelihood, HDR contours, samples, ellipse, reported hypocenter."""
    c = demo.cfg
    if not r.get("ok"):
        return
    if c["show_cloud"]:
        xs, zs, ll = ((r["zxs"], r["zzs"], r["zll"]) if zoom
                      else (r["xs"], r["zs"], r["ll"]))
        # shade the region holding 99% of the likelihood
        rel = np.ma.masked_where(ll < r["ll_mask"], np.exp(ll - r["llmax"]))
        ax.pcolormesh(xs, zs, rel, cmap=CLOUD_CMAP, shading="auto",
                      alpha=0.8, zorder=2)
        lv = sorted(r["ll_levels"])
        if lv[0] < lv[1]:
            ax.contour(xs, zs, ll, levels=lv, colors=[HDR_COLOUR, HDR_COLOUR],
                       linestyles=["--", "-"], linewidths=1.2, zorder=3)
    post, sol = r["post"], r["sol"]
    if c["show_samples"] and post.get("scatter") is not None:
        sc = post["scatter"]
        ax.plot(sc[:, 0], sc[:, 2], ".", ms=2.5 if zoom else 1.5, color="k",
                alpha=0.4, zorder=5)
    ax.add_patch(_ellipse(post, sol, c["confidence"], ec="w", lw=2.4, zorder=6))
    ax.add_patch(_ellipse(post, sol, c["confidence"], ec="k", lw=0.9, zorder=6))
    ax.plot(sol[0], sol[2], "o", ms=9 if zoom else 7, mfc="w", mec="k", zorder=7)


def draw(demo, fig, axes, r):
    c = demo.cfg
    ax, axz, axr = axes["section"], axes["zoom"], axes["residuals"]
    for a in (ax, axz, axr):
        a.clear()
    truth = demo.truth
    ev = r["event"]

    # ---- section: model, grid, rays, cloud, stations
    vimg = truth.v[:, 1, :].T
    vext = (truth.x[0], truth.x[-1], truth.z[-1], truth.z[0])
    for a in (ax, axz):
        a.imshow(vimg, extent=vext, cmap="Blues", vmin=vimg.min() - 3.0,
                 vmax=vimg.max() + 2.0, aspect="auto", interpolation="nearest",
                 zorder=0)
    if c["show_grid"]:
        from matplotlib.collections import LineCollection
        g = r["grid"]                             # the locator's grid
        segs = ([[(gx, g.z[0]), (gx, g.z[-1])] for gx in g.x]
                + [[(g.x[0], gz), (g.x[-1], gz)] for gz in g.z])
        for a, lw in ((ax, 0.3), (axz, 0.5)):
            a.add_collection(LineCollection(segs, colors="w", linewidths=lw,
                                            alpha=0.6, zorder=1))
    layers = sorted(c["layers"])
    for n, (top, v0, grad) in enumerate(layers):
        if n:
            ax.axhline(top, color="0.3", lw=0.8, ls=":", zorder=1)
        bot = layers[n + 1][0] if n + 1 < len(layers) else c["depth"]
        ax.text(c["width"] * 0.995, (top + min(bot, c["depth"])) / 2,
                f"{v0:.1f}-{v0 + grad * (min(bot, c['depth']) - top):.1f} km/s",
                ha="right", va="center", fontsize=8, color="0.25", zorder=1)
    if c.get("anomaly"):
        x0, x1, z0, z1, dv = c["anomaly"]
        ax.add_patch(plt_rect(x0, z0, x1 - x0, z1 - z0))
        ax.text(x0, z0 - 0.5, f"anomaly {dv:+.1f} km/s (true model only)",
                fontsize=8, color="#762a83", va="bottom")

    if c["show_rays"]:
        for i, ray in r["rays"].items():
            for a in (ax, axz):
                a.plot(ray[:, 0], ray[:, 2], color=RAY_COLOUR, lw=1.0,
                       alpha=0.8, zorder=4)

    _draw_cloud(ax, demo, r)
    _draw_cloud(axz, demo, r, zoom=True)
    for a, ms in ((ax, 15), (axz, 20)):
        a.plot(ev[0], ev[2], "*", ms=ms, mfc="#ffd92f", mec="k", zorder=8)

    for i, sx in enumerate(c["stations"]):
        sel = i == demo.selected
        ax.plot(sx, 0.0, "v", ms=12, clip_on=False, zorder=9,
                mfc=station_colour(c, i, demo.active[i]), mec="k",
                mew=2.2 if sel else 1.0)
        ax.text(sx, -1.4, f"S{i}", ha="center", va="bottom", fontsize=8,
                clip_on=False, fontweight="bold" if sel else "normal")

    ax.set_xlim(0, c["width"])
    ax.set_ylim(c["depth"], 0)
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("depth (km)")

    # ---- zoom: equal aspect, around the cloud and the truth
    if r.get("ok"):
        (cx, cz), half = r["zoom"]
        x0, x1 = max(cx - half, 0.0), min(cx + half, c["width"])
        z0, z1 = max(cz - half, 0.0), min(cz + half, c["depth"])
        axz.set_xlim(x0, x1)
        axz.set_ylim(z1, z0)
        if (x1 - x0) * (z1 - z0) < 0.5 * c["width"] * c["depth"]:
            ax.add_patch(plt_rect(x0, z0, x1 - x0, z1 - z0, ec="k", ls="-", lw=0.6))
    axz.set_aspect("equal", adjustable="box")
    axz.set_title("zoom (equal aspect)", fontsize=9)
    axz.tick_params(labelsize=8)

    # ---- summary and residuals
    if r.get("ok"):
        sol, post = r["sol"], r["post"]
        sx_ = math.sqrt(post["covariance_km"][0, 0])
        sz_ = math.sqrt(post["covariance_km"][2, 2])
        err = math.hypot(sol[0] - ev[0], sol[2] - ev[2])
        rms = math.sqrt(np.mean([v * v for v in r["residuals"].values()]))
        axes["summary"].set_text(
            f"true hypocenter ({ev[0]:.1f}, {ev[2]:.1f}) km    reported ({sol[0]:.1f}, {sol[2]:.1f}) km"
            f"    error {err:.2f} km\n"
            f"1-sigma x {sx_:.2f} km, depth {sz_:.2f} km    origin time "
            f"{sol[3] - c['origin_time']:+.2f} s    rms {rms:.3f} s    ESS {post['ess']:.0f}")
    else:
        axes["summary"].set_text(r.get("message", ""))
    keys = sorted(r["pick_error"])
    idx = [int(k[1][1:]) for k in keys]
    vals = [r["pick_error"][k] for k in keys]
    axes["bar_station"] = idx
    axes["bars"] = None
    if keys:
        axes["bars"] = axr.bar(
            [f"S{i}" for i in idx], vals,
            color=[LATE_COLOUR if v >= 0 else EARLY_COLOUR for v in vals],
            edgecolor=["k" if i == demo.selected else "none" for i in idx])
        top = max(abs(v) for v in vals)
        if r.get("ok"):
            res = [r["residuals"][k] for k in keys]
            axr.plot(range(len(keys)), res, "o", ms=5, mfc="k", mec="w",
                     zorder=5)
            top = max(top, max(abs(v) for v in res))
        lim = max(0.3, 1.2 * top)
        axr.set_ylim(-lim, lim)
    axr.axhline(0, color="k", lw=0.6)
    axr.set_ylabel("seconds")
    axr.set_title("bars: pick error, observed - predicted at the true "
                  "hypocenter (drag a bar);  dots: residual at the reported "
                  "hypocenter", fontsize=9)
    axr.tick_params(labelsize=8)
    fig.canvas.draw_idle()


def plt_rect(x, y, w, h, ec="#762a83", ls="--", lw=1.2):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, ls=ls, zorder=9)


# ------------------------------------------------------------------- driver
SLIDERS = [  # key, label, min, max, step
    ("event_x", "event x (km)", None, None, 0.5),
    ("event_z", "event depth (km)", None, None, 0.5),
    ("pick_noise", "pick noise (s)", 0.0, 0.5, 0.01),
    ("assumed_error", "assumed error (s)", 0.01, 0.5, 0.01),
    ("alpha", "alpha", 0.0, 0.05, 0.001),
    ("model_error", "model error (%)", -10.0, 10.0, 0.5),
    ("noise_seed", "noise seed", 0, 20, 1),
]
STATION_SLIDERS = [  # what, label, min, max, step
    ("offset", "pick offset (s)", -3.0, 3.0, 0.05),
    ("noise", "pick noise (s)", 0.0, 0.5, 0.01),
    ("error", "assumed error (s)", 0.01, 0.5, 0.01),
]
TOGGLES = [("show_cloud", "likelihood"), ("show_rays", "rays"),
           ("show_grid", "grid lines"), ("show_samples", "posterior samples")]


def make_figure(demo, interactive):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    c = demo.cfg
    fig = plt.figure(figsize=(14.5, 9.0))
    axes = {
        "section": fig.add_axes([0.05, 0.37, 0.58, 0.53]),
        "zoom": fig.add_axes([0.70, 0.645, 0.27, 0.255]),
        "residuals": fig.add_axes([0.05, 0.06, 0.58, 0.16]),
    }
    axes["summary"] = fig.text(0.05, 0.265, "", fontsize=9, family="monospace",
                               linespacing=1.5)

    def tri(colour, label):
        return Line2D([], [], marker="v", ls="", ms=10, mfc=colour, mec="k",
                      label=label)
    fig.legend(handles=[
        Line2D([], [], marker="*", ls="", ms=12, mfc="#ffd92f", mec="k",
               label="true hypocenter"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="w", mec="k", label="reported"),
        Line2D([], [], color="k", lw=1.2, label=f"reported {c['confidence']:.0f}% ellipse"),
        Line2D([], [], color=HDR_COLOUR, lw=1.2, label="68% of likelihood"),
        Line2D([], [], color=HDR_COLOUR, lw=1.2, ls="--", label="95% of likelihood"),
        Patch(color="#fd8d3c", alpha=0.8, label="EDT likelihood"),
        Line2D([], [], color=RAY_COLOUR, lw=1.2, label="FMM ray (true model)"),
        tri(STATION_DEFAULT, "station"),
        tri(STATION_OWN, "own errors"),
        tri(STATION_OFFSET, "pick offset"),
        tri("w", "off"),
    ], loc="upper left", bbox_to_anchor=(0.04, 0.995), ncol=6, fontsize=8,
        frameon=False, columnspacing=1.2)
    state = {"r": demo.compute()}
    draw(demo, fig, axes, state["r"])
    if not interactive:
        return fig, axes

    from matplotlib.widgets import Button, CheckButtons, Slider
    widgets = {}

    def update(_=None):
        state["r"] = demo.compute()
        draw(demo, fig, axes, state["r"])

    def quietly(slider, value):
        slider.eventson = False
        slider.set_val(value)
        slider.eventson = True

    def refresh_station_sliders():
        i = demo.selected
        quietly(widgets["station"], i)
        for what, *_ in STATION_SLIDERS:
            quietly(widgets[what], station_value(c, what, i))

    def slider(y, label, lo, hi, init, step, valfmt=None):
        sl = Slider(fig.add_axes([0.83, y, 0.13, 0.019]), label, lo, hi,
                    valinit=init, valstep=step, valfmt=valfmt)
        sl.label.set_fontsize(9)
        sl.valtext.set_fontsize(9)
        return sl

    def header(y, text):
        fig.text(0.69, y, text, fontsize=9, fontweight="bold")

    DY = 0.029
    # ---- global sliders
    y = 0.585
    for key, label, lo, hi, step in SLIDERS:
        lo = 0.0 if lo is None else lo
        hi = {"event_x": c["width"], "event_z": c["depth"]}.get(key, hi)
        sl = slider(y, label, lo, hi, c[key], step)

        def on(val, key=key):
            c[key] = val
            if key in ("pick_noise", "assumed_error"):
                refresh_station_sliders()
            update()
        sl.on_changed(on)
        widgets[key] = sl
        y -= DY

    # ---- per-station sliders
    y -= 0.006
    header(y + 0.004, "one station")
    y -= DY
    n = len(c["stations"])
    st = slider(y, "edit station", 0, n - 1, demo.selected, 1, valfmt="S%d")

    def on_station(val):
        demo.selected = int(val)
        refresh_station_sliders()
        draw(demo, fig, axes, state["r"])       # highlight only
    st.on_changed(on_station)
    widgets["station"] = st
    y -= DY
    tables = {"offset": "station_offset", "noise": "station_noise",
              "error": "station_error"}
    for what, label, lo, hi, step in STATION_SLIDERS:
        sl = slider(y, label, lo, hi, station_value(c, what, demo.selected), step)

        def on(val, what=what):
            table = c[tables[what]]
            if what == "offset" and val == 0:
                table.pop(demo.selected, None)
            else:
                table[demo.selected] = float(val)
            update()
        sl.on_changed(on)
        widgets[what] = sl
        y -= DY
    bt = Button(fig.add_axes([0.83, y, 0.13, 0.022]),
                "reset station to global values")
    bt.label.set_fontsize(8)

    def on_reset(_):
        for t in tables.values():
            c[t].pop(demo.selected, None)
        refresh_station_sliders()
        update()
    bt.on_clicked(on_reset)
    widgets["reset"] = bt
    y -= DY

    # ---- the locator's grid: set, then rebuild
    y -= 0.006
    header(y + 0.004, "locator grid")
    grid_note = fig.text(0.765, y + 0.004, "", fontsize=8, color="0.35")
    y -= DY
    pending = {"node_x": c["node_x"], "node_z": c["node_z"]}

    def show_grid_note():
        if (pending["node_x"], pending["node_z"]) != (c["node_x"], c["node_z"]):
            grid_note.set_text("changed: press rebuild")
            grid_note.set_color("#b2182b")
        else:
            g = state["r"]["grid"]
            grid_note.set_text(f"{g.x.size} x {g.z.size} nodes; data from a "
                               f"{c['reference_node']:g} km grid")
            grid_note.set_color("0.35")
        fig.canvas.draw_idle()

    for key, label in (("node_x", "horizontal node (km)"),
                       ("node_z", "vertical node (km)")):
        sl = slider(y, label, 0.5, 10.0, c[key], 0.5)

        def on(val, key=key):
            pending[key] = float(val)
            show_grid_note()
        sl.on_changed(on)
        widgets[key] = sl
        y -= DY
    rb = Button(fig.add_axes([0.83, y, 0.13, 0.022]), "rebuild grids")
    rb.label.set_fontsize(8)

    def on_rebuild(_):
        if (pending["node_x"], pending["node_z"]) == (c["node_x"], c["node_z"]):
            return
        grid_note.set_text("rebuilding ...")
        fig.canvas.draw()
        fig.canvas.flush_events()
        c["node_x"], c["node_z"] = pending["node_x"], pending["node_z"]
        update()
        show_grid_note()
    rb.on_clicked(on_rebuild)
    widgets["rebuild"] = rb
    show_grid_note()

    # ---- display toggles
    cax = fig.add_axes([0.665, 0.025, 0.10, 0.105], frameon=False)
    cb = CheckButtons(cax, [lab for _k, lab in TOGGLES], [c[k] for k, _l in TOGGLES])
    for t in cb.labels:
        t.set_fontsize(9)

    def on_toggle(label):
        key = next(k for k, lab in TOGGLES if lab == label)
        c[key] = not c[key]
        draw(demo, fig, axes, state["r"])
    cb.on_clicked(on_toggle)
    widgets["toggles"] = cb
    fig.text(0.05, 0.008, "click the section to move the event; click a "
             "station to switch it on/off and select it", fontsize=8, color="0.3")

    ax = axes["section"]

    def station_hit(event):
        """Index of the station whose marker or label is under the mouse.
        Markers and labels stick out above the axes, so this is tested in
        screen pixels, not by which axes was clicked."""
        pt = fig.dpi / 72.0                       # pixels per point
        best, best_dx = None, None
        for i, sx in enumerate(c["stations"]):
            px, py = ax.transData.transform((sx, 0.0))
            dx, dy = abs(event.x - px), event.y - py
            if dx <= 9 * pt and -9 * pt <= dy <= 24 * pt:
                if best is None or dx < best_dx:
                    best, best_dx = i, dx
        return best

    def on_click(event):
        if event.button != 1 or fig.canvas.widgetlock.locked():
            return
        i = station_hit(event)
        if i is not None:
            demo.active[i] = not demo.active[i]
            demo.selected = i
            refresh_station_sliders()
            update()
            return
        if event.inaxes is not ax:
            return
        c["event_x"], c["event_z"] = float(event.xdata), float(event.ydata)
        quietly(widgets["event_x"], c["event_x"])
        quietly(widgets["event_z"], c["event_z"])
        update()
    fig.canvas.mpl_connect("button_press_event", on_click)

    # ---- drag a pick-error bar = add that much to the station's pick
    axr = axes["residuals"]
    off_lo, off_hi = next((lo, hi) for w, _l, lo, hi, _s in STATION_SLIDERS
                          if w == "offset")
    drag = {}

    def on_bar_press(event):
        if (event.inaxes is not axr or event.button != 1 or event.xdata is None
                or fig.canvas.widgetlock.locked() or not axes.get("bars")):
            return
        k = int(round(event.xdata))
        if not 0 <= k < len(axes["bar_station"]) or abs(event.xdata - k) > 0.45:
            return
        i = axes["bar_station"][k]
        # pixels -> seconds as at the press, so the scale cannot shift
        # under the mouse during the drag
        to_s = axr.transData.inverted().frozen()
        label = axr.text(k + 0.45, 0.0, "", fontsize=8, va="center", zorder=6,
                         bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
        drag.update(i=i, k=k, bar=axes["bars"][k], h0=axes["bars"][k].get_height(),
                    label=label,
                    to_s=to_s, y0=to_s.transform((event.x, event.y))[1],
                    px=abs(to_s.transform((0, 1))[1] - to_s.transform((0, 0))[1]),
                    offset0=station_value(c, "offset", i))

    def on_bar_move(event):
        if not drag:
            return
        y = drag["to_s"].transform((event.x, event.y))[1]
        new = float(np.clip(drag["offset0"] + y - drag["y0"], off_lo, off_hi))
        drag["new"] = new
        h = drag["h0"] + new - drag["offset0"]
        drag["bar"].set_height(h)
        drag["bar"].set_color(LATE_COLOUR if h >= 0 else EARLY_COLOUR)
        drag["bar"].set_edgecolor("k")
        lo, hi = axr.get_ylim()                 # the panel rescales on release
        pad = 0.06 * (hi - lo)
        drag["label"].set_position((drag["k"] + 0.45,
                                    min(max(h, lo + pad), hi - pad)))
        drag["label"].set_text(f"offset {new:+.2f} s")
        fig.canvas.draw_idle()

    def on_bar_release(event):
        if not drag:
            return
        if event.x is not None and event.y is not None:
            on_bar_move(event)
        i, offset0, px = drag["i"], drag["offset0"], drag["px"]
        offset = round(drag.get("new", offset0), 2)
        drag.clear()
        if abs(offset) <= max(0.02, 4 * px):    # snap back to no offset
            offset = 0.0
        if offset == round(offset0, 2):
            draw(demo, fig, axes, state["r"])   # put the handle back
            return
        if offset == 0.0:
            c["station_offset"].pop(i, None)
        else:
            c["station_offset"][i] = offset
        demo.selected = i
        refresh_station_sliders()
        update()

    fig.canvas.mpl_connect("button_press_event", on_bar_press)
    fig.canvas.mpl_connect("motion_notify_event", on_bar_move)
    fig.canvas.mpl_connect("button_release_event", on_bar_release)
    fig._demo_widgets = widgets     # keep references alive
    return fig, axes


def _parse_value(text):
    import ast
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--save", metavar="PNG", help="render one picture and exit")
    ap.add_argument("--set", metavar="KEY=VALUE", action="append", default=[],
                    help="override a CONFIG entry (Python literal), repeatable")
    ap.add_argument("--off", metavar="I", type=int, action="append", default=[],
                    help="start with station I switched off, repeatable")
    args = ap.parse_args(argv)

    cfg = dict(CONFIG)
    for item in args.set:
        key, _, val = item.partition("=")
        if key not in cfg:
            ap.error(f"unknown CONFIG key {key!r}; choose from {', '.join(cfg)}")
        cfg[key] = _parse_value(val)

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("building traveltime grids ...", flush=True)
    demo = Demo(cfg)
    for i in args.off:
        demo.active[i] = False
    fig, _axes = make_figure(demo, interactive=not args.save)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f"wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
