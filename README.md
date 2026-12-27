# Welcome to the *PyKonal-EDT* repository!

# This is a hard fork of the original PyKonal package (https://github.com/malcolmw/pykonal) with serveral significant changes:

1) An Equal Differential Time solver (similar to NonLinLoc) which replaces the Differential Evolution (scipy) solver
2) A SeisComP (via locext) compatible plugin to use in SCOLV
3) A ObsPy-based locator which works with Event objects, optionally using same SC parameters 
4) A new 2D toy demo to see how the locator works
5) The ability to trace additional same-type phases (e.g. PP. ScS, etc)
6) Various tune-ups and bug fixes


## Installation    
To install this version specifically (which is required for PyVoroTomo v2), either download the package, unzip and install
$ pip install ./pykonal-EDT

or, via pip using the github path
$ pip install git+https://github.com/filefolder/pykonal-EDT.git

## Interactive 2-D demo

![PyKonal-EDT 2-D demo: stations over a layered crust, rays, the EDT likelihood and posterior around the reported hypocenter, and the pick errors per station](pykonal_demo_screenshot.png)

`demo/edt_demo_2d.py` shows the locator at work on a vertical slice of a layered crust: stations along the surface, a synthetic earthquake, its rays, the EDT likelihood and posterior samples, and the reported hypocenter with its uncertainty. Everything is computed by the package itself. Sliders change the event, the pick noise and assumed errors, the model error and the locator's grid; click the section to move the event, click a station to switch it on or off, and drag a station's bar to give its pick an offset.

    python demo/edt_demo_2d.py                     # interactive window (needs matplotlib)
    python demo/edt_demo_2d.py --save demo.png     # one picture, no window
    python demo/edt_demo_2d.py --set event_x=30 --set pick_noise=0.3

## Choosing a grid spacing and vertical ratio
The tables below show how much traveltime error the grid itself introduces, measured for a 1-D AK135 Earth (P waves) against exact TauP first-arrival times. Traveltime tables were built as in production: spherical grid, `PointSourceSolver` with the source at a surface station, values stored as float32 and read with trilinear interpolation.

- **Spacing h** is the horizontal node interval; **ratio** is vertical/horizontal spacing (dz = ratio × h).
- **P95 error** is the 95th-percentile absolute traveltime error over all test events (excluding events at 0 km depth) and epicentral distances up to the model width (0–90° for global). Event depths: local 2–30 km, regional 5–200 km, global 15–600 km.
- The most accurate ratio at each spacing is in **bold**.
- **Grid size** is one full 3-D traveltime table per station and phase (float32, before compression).
- Errors along diagonal azimuths were similar to or smaller than along the grid axes. S-wave errors are roughly 1.7× larger.
- — means not run (too large).

**Local (200 km wide, 80 km deep)**

| Spacing h (km) | P95 error, ratio 1.0 (ms) | ratio 0.5 | ratio 0.2 | Optimal ratio | Grid size, ratio 1.0 (MB) | ratio 0.5 | ratio 0.2 |
|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | **42** | 48 | 65 | 1.0 | 13.1 | 26.0 | 64.8 |
| 3 | **80** | 132 | 191 | 1.0 | 0.52 | 1.0 | 2.5 |
| 5 | 258 | **221** | 314 | 0.5 | 0.11 | 0.22 | 0.54 |
| 10 | 1,206 | **442** | 613 | 0.5 | 0.02 | 0.03 | 0.07 |
| 20 | 4,091 | 1,286 | **1,214** | 0.2 | <0.01 | <0.01 | 0.01 |
| 30 | 7,226 | 3,018 | **1,831** | 0.2 | <0.01 | <0.01 | <0.01 |
| 50 | 13,266 | 6,721 | **3,155** | 0.2 | <0.01 | <0.01 | <0.01 |

**Regional (600 km wide, 300 km deep)**

| Spacing h (km) | P95 error, ratio 1.0 (ms) | ratio 0.5 | ratio 0.2 | Optimal ratio | Grid size, ratio 1.0 (MB) | ratio 0.5 | ratio 0.2 |
|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | 42 | **41** | 60 | 0.5 | 435 | 868 | 2,169 |
| 3 | 178 | **121** | 181 | 0.5 | 16.3 | 32.5 | 81.0 |
| 5 | 270 | **205** | 300 | 0.5 | 3.6 | 7.1 | 17.6 |
| 10 | 471 | **395** | 531 | 0.5 | 0.46 | 0.91 | 2.2 |
| 20 | 825 | **742** | 1,015 | 0.5 | 0.06 | 0.12 | 0.29 |
| 30 | 3,509 | **930** | 1,548 | 0.5 | 0.02 | 0.04 | 0.09 |
| 50 | 9,034 | 2,745 | **2,200** | 0.2 | <0.01 | <0.01 | 0.02 |

**Global (20,000 km wide, 3,100 km deep, P to 90°)**

| Spacing h (km) | P95 error, ratio 1.0 (ms) | ratio 0.5 | ratio 0.2 | Optimal ratio | Grid size, ratio 1.0 (MB) | ratio 0.5 | ratio 0.2 |
|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | — | — | — | — | — | — | — |
| 3 | 132 | **91** | — | 0.5 | 184,074 | 367,792 | — |
| 5 | **149** | 180 | 197 | 1.0 | 39,764 | 79,464 | 198,563 |
| 10 | **274** | 347 | 417 | 1.0 | 4,981 | 9,946 | 24,841 |
| 20 | 732 | **637** | 906 | 0.5 | 625 | 1,246 | 3,110 |
| 30 | 1,699 | **821** | 1,370 | 0.5 | 187 | 371 | 925 |
| 50 | **1,166** | 1,765 | 2,131 | 1.0 | 40.5 | 80.4 | 200 |

Note: a ratio of 0.2 costs the most nodes but is rarely the most accurate except at coarse spacings, as it biases arrivals early.

## Later phases: PP, SS, pP, PcP, ... (experimental)

> **Experimental.** This tracer is new and has only been checked against TauP in 1-D models (AK135). Its interface may change, and its results in 3-D models should be checked before they are relied on.

`pykonal.phases.trace_phase` traces a phase that bounces once, off the surface (PP, SS, pP, sS) or off the core-mantle boundary (PcP, ScS), as two direct legs of one wave type: one in a traveltime field from the event, one in the station's field (the same tables a direct P uses). The bounce point is where the summed leg times are stationary: a saddle for PP and SS (slowest along the path, fastest across it), a minimum for depth phases and core reflections. It is found on the grid's top face (surface bounces) or base (core-mantle boundary), and the phase fails with the reason if the grid does not reach that surface or contain the bounce point.

```python
from pykonal.phases import trace_pick, source_field

ev = {"P": source_field(vp, event)}      # one solve per event ("S" for SS, sS, ScS)
st = {"P": station_p_table}               # the table a direct P uses
for label in ("P", "PP", "pP"):           # three picks, one event-station pair
    out = trace_pick(label, ev, st, event, station)
    out.time, out.ray, out.kind           # ray: event -> (bounce ->) station
```

Picks are told apart by label: a P and a PP pick from the same event and station are two picks, using the same station table two ways. `trace_pick` routes each label: first arrivals (the labels the locator accepts) are read from the station's table directly, bounced phases go through `trace_phase`, anything else is refused. `phase_map` cannot map a later phase such as PP onto a first-arrival table.

In a whole-mantle AK135 grid (0.5 deg x 50 km), against TauP at 40-105 deg: PP, SS, PcP and ScS times are within the grid's direct-wave error (about 1 s per leg here), with bounce points 0-9 km from TauP's. Depth phases need the event a few nodes below the surface: each pass through a coarse grid's top layer and the short leg near the source add error (on 1 deg x 100 km nodes pP was 2-4 s late; on 0.5 deg x 50 km it matched direct P). Converted phases (PS, SP, ...) are left out: their legs are in different velocity models, which needs a joint P-S inversion. Core phases (PKP, SKS) are not yet supported.

## Citation
If you make use of this code in published work, probably best to cite the original White *et al.* (2020) (hopefully more TBA :)


## References
1. Sethian, J. A. (1996). A fast marching level set method for monotonically advancing fronts. *Proceedings of the National Academy of Sciences, 93*(4), 1591–1595. https://doi.org/10.1073/pnas.93.4.1591
2. White, M. C. A., Fang, H., Nakata, N., & Ben-Zion, Y. (2020). PyKonal: A Python Package for Solving the Eikonal Equation in Spherical and Cartesian Coordinates Using the Fast Marching Method. *Seismological Research Letters, 91*(4), 2378-2389. https://doi.org/10.1785/0220190318

