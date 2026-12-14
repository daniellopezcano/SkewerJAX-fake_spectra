"""The default (stream) mode against the matched mode, one option at a time (notebook 2), and the default with
fake_spectra's box conventions (notebooks 3 and 6, ``box_conventions_spec``).

A calculation on the stream route is a **spec**: the gas physics of its cells (the options of ``gas_to_cells``, computed
by the pass of ``stream.stream_cells``), its frame ("exact": the ``ExactFrame`` of ``stream.box_skewers``; "snapshot":
fake_spectra's ``SnapshotFrame``) and the options of ``stream.tiles_optical_depth``. ``mode_spec`` reads both modes from
SkewerJAX-core itself: the default is ``tiles_optical_depth``'s own defaults with ``modes.DEFAULT_CELLS``, a matched mode
those defaults updated with ``modes.mode_options(mode, ...)`` and ``modes.mode_cells(mode)``, so that nothing here can
drift from the core. The core has one matched mode per version of fake_spectra (``modes.FAKE_SPECTRA``): "matched"
follows bee01c8 (PR #77), "matched_v0" 2aebe44, whose options are also those of ff5844d (the PR's base); a spec records
the version it follows (``"fake_spectra"``, None for the default). ``switched`` gives a spec with some options taken from another one; ``physics_configs`` the gas
physics that a set of specs needs, for one pass; ``run_spec`` the optical depth of a spec; ``density_along`` the density
of the pieces along the skewer, on equal position pixels.

``box_conventions_spec`` is the default with fake_spectra's single-epoch periodic box (``BOX_CONVENTIONS``), read from the
core's record of those values (``modes.matched_tau``) and not from the rest of the matched mode, which follows one given
version of fake_spectra: fake_spectra's PR #77 (bee01c8) changed none of the five, so notebooks 3 and 6 compare the
default with either version of fake_spectra through it.
"""

from __future__ import annotations

import inspect
import json

import numpy as np

TAU_OPTIONS = (  # the options of stream.tiles_optical_depth that set what is computed
    "pieces",
    "chord_quadrature",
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
    "tautail_metals",
    "pixel_average",
)
CELL_OPTIONS = ("mass_unit", "T_constants", "x_HI_model", "cloudy_density", "cloudy_interpolation")
BOX_CONVENTIONS = ("velocity_period", "a_eff", "hubble_flow", "aH_ref", "pixel_average")
"""fake_spectra's conventions of a single-epoch periodic box (notebook 2, family I): the period, one scale factor for the
density, the linear Hubble flow and its slope, and what a pixel reports."""


def box_conventions_spec(nbins: int, dv: float, H) -> dict:
    """The spec of the default mode with fake_spectra's box conventions (``BOX_CONVENTIONS`` at its values,
    ``modes.matched_tau``), on ``nbins`` pixels of ``dv`` [km/s] for the snapshot of header ``H``; every other option the
    default's, the ``ExactFrame`` kept. The same for every version of fake_spectra: PR #77 changed none of the five."""
    from skewerjax.simulations import modes as S

    fs = S.matched_tau(nbins * dv, H.a, H.velfac_kms_per_cMpc)
    return dict(mode_spec("default", nbins, dv, H), **{k: fs[k] for k in BOX_CONVENTIONS})


def mode_spec(mode: str, nbins: int, dv: float, H) -> dict:
    """The spec of SkewerJAX's ``mode`` ("default", "matched": fake_spectra bee01c8, or "matched_v0": 2aebe44 / ff5844d)
    on ``nbins`` pixels of ``dv`` [km/s] for the snapshot of header ``H``: dict(cells={gas_to_cells options},
    frame="exact" | "snapshot", fake_spectra=the version the mode follows (None for the default), **{TAU_OPTIONS})."""
    from skewerjax.simulations import modes as S
    from skewerjax.simulations import stream as st

    sig = inspect.signature(st.tiles_optical_depth).parameters
    tau = {k: sig[k].default for k in TAU_OPTIONS}
    mo = S.mode_options(mode, nbins, dv, H)
    cells = S.mode_cells(mode)
    unknown = sorted(set(mo["tau"]) - set(TAU_OPTIONS))
    if unknown:
        raise ValueError(f"mode_options({mode!r}) sets options this comparison does not know: {unknown}.")
    tau.update(pieces=mo["pieces"], **mo["tau"])
    return dict(cells=cells, frame=mo["frame"], fake_spectra=mo["fake_spectra"], **tau)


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
