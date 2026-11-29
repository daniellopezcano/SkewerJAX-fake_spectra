"""The default (stream) mode against the matched mode, one option at a time (notebook 2).

A calculation on the stream route is a **spec**: the gas physics of its cells (the options of ``gas_to_cells``, computed
by the pass of ``stream.stream_cells``), its frame ("exact": the ``ExactFrame`` of ``stream.box_skewers``; "snapshot":
fake_spectra's ``SnapshotFrame``) and the options of ``stream.tiles_optical_depth``. ``mode_spec`` reads both modes from
SkewerJAX-core itself: the default is ``tiles_optical_depth``'s own defaults with ``modes.DEFAULT_CELLS``, the matched mode
those defaults updated with ``modes.mode_options("matched", ...)`` and ``modes.MATCHED_CELLS``, so that nothing here can
drift from the core. ``switched`` gives a spec with some options taken from another one; ``physics_configs`` the gas
physics that a set of specs needs, for one pass; ``run_spec`` the optical depth of a spec; ``density_along`` the density
of the pieces along the skewer, on equal position pixels.
"""

from __future__ import annotations

import inspect
import json

import numpy as np

TAU_OPTIONS = (  # the options of stream.tiles_optical_depth that set what is computed
    "pieces",
    "chord_weight",
    "profile",
    "detuning",
    "voigt",
    "wing_tolerance",
    "a_eff",
    "b_constants",
    "hubble_flow",
    "aH_ref",
    "velocity_period",
    "tautail",
    "pixel_average",
)
CELL_OPTIONS = ("mass_unit", "T_constants", "x_HI_model", "cloudy_density", "cloudy_interpolation")


def mode_spec(mode: str, nbins: int, dv: float, H) -> dict:
    """The spec of SkewerJAX's ``mode`` ("default" or "matched") on ``nbins`` pixels of ``dv`` [km/s] for the snapshot of
    header ``H``: dict(cells={gas_to_cells options}, frame="exact" | "snapshot", **{TAU_OPTIONS})."""
    from skewerjax.simulations import modes as S
    from skewerjax.simulations import stream as st

    sig = inspect.signature(st.tiles_optical_depth).parameters
    tau = {k: sig[k].default for k in TAU_OPTIONS}
    mo = S.mode_options(mode, nbins, dv, H)
    if mode == "default":
        cells = dict(S.DEFAULT_CELLS)
    elif mode == "matched":
        cells = dict(S.MATCHED_CELLS)
    else:
        raise ValueError(f"mode must be 'default' or 'matched', got {mode!r}.")
    unknown = sorted(set(mo["tau"]) - set(TAU_OPTIONS))
    if unknown:
        raise ValueError(f"mode_options({mode!r}) sets options this comparison does not know: {unknown}.")
    tau.update(pieces=mo["pieces"], **mo["tau"])
    return dict(cells=cells, frame=mo["frame"], **tau)


def switched(base: dict, other: dict, keys=(), **extra) -> dict:
    """``base`` with the options ``keys`` (cell options, ``frame`` or tau options) at their value in ``other``, then
    ``extra`` set as given."""
    out = dict(base, cells=dict(base["cells"]))
    for k in (*keys, *extra):
        if k not in CELL_OPTIONS and k not in TAU_OPTIONS and k != "frame":
            raise ValueError(f"unknown option {k!r}: the options are {CELL_OPTIONS + TAU_OPTIONS + ('frame',)}.")
    for k in keys:
        if k in CELL_OPTIONS:
            out["cells"][k] = other["cells"][k]
        else:
            out[k] = other[k]
    for k, x in extra.items():
        if k in CELL_OPTIONS:
            out["cells"][k] = x
        else:
            out[k] = x
    return out


def differences(a: dict, b: dict) -> dict:
    """{option: (value in a, value in b)} for every option where the specs differ."""
    out = {k: (a["cells"][k], b["cells"][k]) for k in CELL_OPTIONS if a["cells"][k] != b["cells"][k]}
    out.update({k: (a[k], b[k]) for k in ("frame", *TAU_OPTIONS) if a[k] != b[k]})
    return out


def physics_configs(specs) -> tuple:
    """The gas physics that the specs need, once each: ({config name: gas_to_cells options} for ``stream_cells``, a
    function spec -> its config name)."""
    key = lambda s: json.dumps(s["cells"], sort_keys=True)  # noqa: E731
    configs = {}
    for s in specs:
        configs.setdefault(key(s), dict(s["cells"]))
    names = {k: f"cells{i}" for i, k in enumerate(configs)}
    return {names[k]: c for k, c in configs.items()}, lambda s: names[key(s)]


def run_spec(store, spec: dict, config_of, paths, tile_of, frames: dict, v, lines) -> np.ndarray:
    """tau (N_lines, N_sk, N_v) of ``spec`` from the store of one pass (``physics_configs``); ``frames``: {"exact": the
    ExactFrame, "snapshot": the SnapshotFrame}."""
    from skewerjax.simulations import stream as st

    taus, _ = st.tiles_optical_depth(
        store, config_of(spec), paths, tile_of, frames[spec["frame"]], v, lines, **{k: spec[k] for k in TAU_OPTIONS}
    )
    return np.asarray(taus["tau"])


def density_along(lo, hi, value, length: float, n: int) -> np.ndarray:
    """The mean of ``value`` over each of ``n`` equal pixels of [0, length), from pieces [lo, hi] (shorter than
    ``length``) of constant value, overlapping or not, wrapped periodically: exact overlaps, no sampling."""
    lo, hi, value = (np.asarray(x, dtype=np.float64).ravel() for x in (lo, hi, value))
    if np.any(hi < lo) or np.any(hi - lo >= length):
        raise ValueError("every piece needs lo <= hi and hi - lo < length.")
    shift = np.floor(lo / length) * length
    lo, hi = lo - shift, hi - shift  # lo in [0, length)
    over = hi > length
    lo = np.concatenate([lo, np.zeros(int(over.sum()))])
    hi = np.concatenate([np.minimum(hi, length), hi[over] - length])
    value = np.concatenate([value, value[over]])
    pts = np.concatenate([lo, hi])
    o = np.argsort(pts, kind="stable")
    pts, dslope = pts[o], np.concatenate([value, -value])[o]
    slope = np.cumsum(dslope)  # the density summed over the pieces just after each breakpoint
    cum = np.concatenate([[0.0], np.cumsum(slope[:-1] * np.diff(pts))])  # its integral up to each breakpoint
    edges = np.linspace(0.0, length, int(n) + 1)
    at = np.interp(edges, pts, cum, left=0.0, right=cum[-1])
    return np.diff(at) / np.diff(edges)
