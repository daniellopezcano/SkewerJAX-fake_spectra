"""The figures of the notebooks, in the style of SkewerJAX-core (``skewerjax.utils.plotting``: ``use_style``, the
palette, the colour maps, the labels, the panel letters):

* notebook 1 (the convergence with the pixels): ``plot_runs``, with the curves of ``grid_curves`` and
  ``calculation_curves``;
* notebook 2 (the default against the matched mode): ``plot_switch``, and ``plot_dag``, the architecture of this
  repository (``dag.FS_DAG``: SkewerJAX-core's pipeline with fake_spectra as the external reference);
* notebook 3 (the default against fake_spectra's two kernels): ``plot_switch``;
* notebook 4 (memory): ``plot_sweep_timelines``, ``plot_sweep_memory_stages``, ``plot_sweep_memory_scaling``;
* notebook 5 (time): ``plot_sweep_stages``, ``plot_sweep_scaling``, ``plot_sweep_cpu``, ``plot_sweep_threads`` (the
  CPU sets), ``plot_line_sets`` (Lyα against Lyα + Si III);
* notebooks 4 and 5, two versions of fake_spectra: ``plot_fs_versions`` (its time and memory and SkewerJAX's speed-ups
  with each, the reference version dashed).

The sweep figures take the rows of ``campaign.rows`` (one per configuration: ``x``, ``label``, ``tick``, ``records``
{setup: the mean of its runs}, ``missing``).

Import the style from ``skewerjax.utils.plotting`` and the figures from here; the theme's colours (``FG``, ``BG``,
``DIM``) follow ``use_style`` in both modules."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from skewerjax.utils import plotting as _style
from skewerjax.utils.plotting import FONT_MIN, LABELS, PALETTE, _legend, _textbox, add_panel_letters

# The theme's colours (FG, BG, DIM, THEME) are rebound by ``use_style``: it updates this module too.
BG = DIM = FG = None
_style.register_themed(__name__)


# --------------------------------------------------------------------------- shared: the codes and modes, small helpers
# Every mode of a curve has one colour and one line style, the same in every figure. Only fake_spectra is dashed.
CODE_MODES = {
    "default": dict(color=PALETTE["blue"], ls="-", label="default"),
    "fake_spectra": dict(color=PALETTE["red"], ls="--", label="fake_spectra"),
    "matched": dict(color=PALETTE["green"], ls="-.", label="matched"),
    "default+switch": dict(color=PALETTE["purple"], ls=":", label="default + switch"),
    "matched-switch": dict(color=PALETTE["cyan"], ls=(0, (3, 1, 1, 1, 1, 1)), label="matched − switch"),
}


def _residual_axis(ax, limit: float, linthresh: float):
    """A residual row: symmetric-log axis, fixed limits, one tick every three decades, a line at 0."""
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.6)
    ax.set_ylim(-limit, limit)
    top = int(np.floor(np.log10(limit)))
    exps = np.arange(top, int(np.floor(np.log10(linthresh))) - 1, -3)
    ax.set_yticks([*(-(10.0**e) for e in exps), 0.0, *(10.0**e for e in exps[::-1])])
    ax.minorticks_off()
    ax.axhline(0.0, color=FG, lw=0.8)


def _fmt_s(t: float) -> str:
    """A duration [s] for the bar labels: 3 significant digits, thousands with a separator."""
    return f"{t:,.0f} s" if t >= 100 else f"{t:.3g} s"


def _stage_spans(markers, t_end):
    """[(t0, t1, name)] of the stages between consecutive markers [(t, name)], the last one to ``t_end``."""
    out = []
    for (t0, n), (t1, _) in zip(markers, list(markers[1:]) + [(t_end, None)]):
        out.append((t0, t1, n))
    return out


# --------------------------------------------------------------------------- convergence with the pixels (notebook 1)
# Two families of figures, every run drawn as its pixels against a reference run:
# * one calculation on every pixel grid (``grid_curves``): colour = grid (``CMAPS["density"]``, Tol's rainbow without its
#   white end, purple = coarse to brown = fine), the coarse grids wider underneath;
# * every calculation on one grid (``calculation_curves``): colour and style = calculation (``CODE_MODES``'s colours):
#   fake_spectra the thick translucent band underneath, the matched mode dashed on top of it, the default dotted (its
#   pixels varied) and dash-dotted (its sampling of the path varied).
CALCULATION_STYLES = {
    "fake_spectra": dict(
        color=CODE_MODES["fake_spectra"]["color"], ls="-", lw=5.0, alpha=0.55, marker="D", ms=4.0, label="fake_spectra"
    ),
    "fake_spectra_ref": dict(
        color=PALETTE["yellow"], ls=(0, (5, 2)), lw=2.0, alpha=0.95, marker="v", ms=4.0, label="fake_spectra (reference version)"
    ),  # the version the current one is compared with (versions.FS_REFERENCE), dashed
    "matched": dict(
        color=CODE_MODES["matched"]["color"], ls=(0, (4, 2)), lw=2.2, alpha=0.95, marker="o", ms=4.0, label="SkewerJAX matched"
    ),
    "default_pixels": dict(
        color=CODE_MODES["default"]["color"],
        ls=(0, (1, 1.3)),
        lw=2.4,
        alpha=0.95,
        marker="s",
        ms=6.0,
        label="SkewerJAX default, pixels varied",
    ),  # larger: the path-varied points often sit on it
    "default_path": dict(
        color=PALETTE["cyan"],
        ls=(0, (6, 1.5, 1, 1.5)),
        lw=2.2,
        alpha=0.95,
        marker="^",
        ms=3.5,
        label="SkewerJAX default, path varied",
    ),
}


def relative_to_reference(y, ref) -> np.ndarray:
    """(ref - y) / ref, NaN where ref = 0 (no relative difference there: fake_spectra's pixels beyond its ``tautail``)."""
    y, ref = np.asarray(y, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    has = ref != 0.0
    return np.where(has, (ref - y) / np.where(has, ref, 1.0), np.nan)


def _tex_power(x: float) -> str:
    """x as TeX: 10^{k} for a power of ten, else a.b \\times 10^{k}."""
    k = int(np.floor(np.log10(x)))
    m = x / 10.0**k
    return f"10^{{{k}}}" if np.isclose(m, 1.0) else f"{m:.2g} \\times 10^{{{k}}}"


def grid_curves(taus: dict, v_max: float, labels: dict | None = None) -> list:
    """The curves of one calculation at every level of ``taus`` ({level: tau}), for ``plot_runs``: coloured by level, from
    the coarsest (the smallest key: purple, widest) to the finest (brown, narrowest, on top). The level is the number of
    pixels by default (label n and dv); ``labels`` ({level: text}) names another one, e.g. the sampling of the path, the
    pixels of each run then being those of its tau."""
    levels = sorted(taus)
    cmap = mpl.colormaps[_style.CMAPS["density"]]
    out = []
    for k, m in enumerate(levels):
        f = k / max(len(levels) - 1, 1)
        n = int(np.size(taus[m]))
        label = labels[m] if labels is not None else rf"$n = {n:,}$, $dv = {v_max / n:.3g}$ km/s"
        out.append(
            dict(
                n=n,
                tau=taus[m],
                color=cmap(0.22 + 0.76 * f),
                ls="-",
                lw=4.0 - 2.5 * f,
                alpha=0.9,
                marker="o",
                ms=6.0 - 4.0 * f,
                label=label,
            )
        )
    return out


def calculation_curves(taus: dict, labels: dict | None = None) -> list:
    """The curves of every calculation of ``taus`` ({calculation: tau}, keys of ``CALCULATION_STYLES``; each on its own
    pixels, n = its size) at one level, for ``plot_runs``; ``labels`` ({calculation: text}) replaces the style's labels."""
    out = []
    for code, tau in taus.items():
        if code not in CALCULATION_STYLES:
            raise ValueError(f"the calculations must be keys of CALCULATION_STYLES {tuple(CALCULATION_STYLES)}, got {code!r}.")
        style = dict(CALCULATION_STYLES[code])
        if labels and code in labels:
            style["label"] = labels[code]
        out.append(dict(n=int(np.size(tau)), tau=tau, **style))
    return out


def _banded_residual_axis(ax, worst: float, linthresh: float, bands, max_limit: float) -> list:
    """A residual axis (``_residual_axis``) up to the decade above ``worst`` (at most ``max_limit``), with |difference|
    below each of ``bands`` shaded: nested rings, a darker grey for each smaller band. Returns the band patches (for the
    legend), widest first."""
    bands = sorted((float(b) for b in bands), reverse=True)
    limit = min(10.0 ** np.ceil(np.log10(max(worst, 10 * linthresh, 10 * (bands[0] if bands else 0.0)))), max_limit)
    _residual_axis(ax, limit, linthresh)
    shades = []  # each band its own ring, so that every one keeps its shade
    for k, b in enumerate(bands):
        inner = bands[k + 1] if k + 1 < len(bands) else 0.0
        alpha = 0.14 + 0.44 * k / max(len(bands) - 1, 1)  # 0.14 (the widest) to 0.58 (the narrowest)
        label = rf"$|{{\rm difference}}| < {_tex_power(b)}$"
        shades.append(ax.axhspan(inner, b, color=PALETTE["grey"], alpha=alpha, lw=0, zorder=1, label=label))
        ax.axhspan(-b, -inner, color=PALETTE["grey"], alpha=alpha, lw=0, zorder=1)
    ax.set_yticks([t for t in ax.get_yticks() if t == 0.0 or abs(t) > linthresh])  # none inside the linear band
    return shades


def plot_runs(
    curves: list,
    reference,
    *,
    v_max: float,
    quantity: str = "tau",
    weak: bool = False,
    linthresh=None,
    bands=(1e-4, 1e-5, 1e-6, 1e-7),
    max_limit: float = 1e3,
    title=None,
    legend_title=None,
    figsize=(22, 10),
):
    """Runs of one line over the whole skewer and their differences to a reference run (notebook
    1_convergence_along_LoS). Top: tau (``quantity="tau"``) or the transmission F = exp(-tau) (``"F"``; with ``weak``,
    1 - F on a log axis, for a line whose F is 1 to many digits) against v, each run drawn as its pixels. Bottom, at each
    run's pixel centres: for tau the relative difference (tau_ref - tau) / tau_ref (``relative_to_reference``; none
    where tau_ref = 0), for F the difference F_ref - F; on a symmetric-log axis linear within ``linthresh`` (default
    1e-7 for tau; for F 1e-7 of the largest 1 - F_ref, at least 1e-16). The differences are points, one per pixel
    centre the run shares with the reference, nothing in between; |difference| below each of ``bands`` is shaded, a
    darker grey for each smaller one. The axis reaches the decade above the largest difference, at most ``max_limit``
    (larger ones, where tau_ref is many decades below tau, are drawn at the edge).

    curves : [dict(n, tau (n,), color, ls, lw, alpha, marker, ms, label)] (``grid_curves``, ``calculation_curves``); pixel i of a grid
        of n is centred at (i + 1/2) v_max / n; the grids are nested (``pixels.pixel_grids``), and each run is compared
        with the reference on the coarser of the two grids (a run finer than the reference at the reference's centres).
        reference : dict(n, tau, label): the reference run; a curve identical to it (same n and values) is not drawn in
        the bottom panel. Returns (fig, axs (2,))."""
    from skewerjax_fs.pixels import on_grid

    if quantity not in ("tau", "F"):
        raise ValueError(f"quantity must be 'tau' or 'F', got {quantity!r}.")
    value = (
        (lambda t: np.asarray(t, dtype=np.float64)) if quantity == "tau" else (lambda t: np.exp(-np.asarray(t, dtype=np.float64)))
    )
    top = (lambda t: value(t)) if not (quantity == "F" and weak) else (lambda t: -np.expm1(-np.asarray(t, dtype=np.float64)))
    log_top = quantity == "tau" or weak
    tau_ref = np.asarray(reference["tau"], dtype=np.float64)
    y_ref = value(tau_ref)
    if linthresh is None:
        linthresh = 1e-7 if quantity == "tau" else max(1e-7 * float(-np.expm1(-tau_ref.max())), 1e-16)
    fig, axs = plt.subplots(2, 1, figsize=figsize, layout="constrained", sharex=True, gridspec_kw=dict(height_ratios=(1.6, 1.2)))
    worst = 0.0
    for k, c in enumerate(curves):
        n, tau = int(c["n"]), np.asarray(c["tau"], dtype=np.float64)
        v = (np.arange(n) + 0.5) * v_max / n
        kw = dict(color=c["color"], ls=c["ls"], lw=c["lw"], alpha=c["alpha"], drawstyle="steps-mid", zorder=2 + k / len(curves))
        y = top(tau)
        axs[0].plot(v, np.where(y > 0, y, np.nan) if log_top else y, label=c["label"], **kw)
        if n == int(reference["n"]) and np.array_equal(tau, tau_ref):
            continue  # the reference itself
        n_ref = y_ref.size
        if n <= n_ref:  # at the run's pixel centres
            y, r = value(tau), on_grid(y_ref, n)
        else:  # a run finer than the reference: at the reference's centres
            y, r, v = on_grid(value(tau), n_ref), y_ref, (np.arange(n_ref) + 0.5) * v_max / n_ref
        d = relative_to_reference(y, r) if quantity == "tau" else r - y
        worst = max(worst, float(np.nanmax(np.abs(d))) if np.any(np.isfinite(d)) else 0.0)
        axs[1].plot(
            v,
            np.clip(d, -max_limit, max_limit),
            ls="none",
            marker=c.get("marker", "o"),
            ms=c.get("ms", 3.0),
            mew=0,
            color=c["color"],
            alpha=c["alpha"],
            zorder=kw["zorder"],
        )
    if log_top:
        axs[0].set_yscale("log")
        peak = max(float(np.nanmax(top(c["tau"]))) for c in curves)
        ref_top = top(tau_ref)
        floor = float(ref_top[ref_top > 0].min()) / 3.0 if np.any(ref_top > 0) else peak * 1e-8
        axs[0].set_ylim(max(floor, peak * 1e-8), peak * 3.0)  # down to the reference's minimum, at most 8 decades
    else:
        axs[0].set_ylim(-0.03, 1.03)
    axs[0].set_ylabel(LABELS["tau"] if quantity == "tau" else (r"$1 - F$" if weak else LABELS["F"]))
    axs[1].set_ylabel(r"$(\tau_{\rm ref} - \tau)\,/\,\tau_{\rm ref}$" if quantity == "tau" else r"$F_{\rm ref} - F$")
    shades = _banded_residual_axis(axs[1], worst, linthresh, bands, max_limit)
    axs[1].set_xlabel(LABELS["v"])
    axs[1].set_xlim(0.0, v_max)
    axs[1].set_title(f"against the reference: {reference['label']}", loc="left", fontsize=FONT_MIN["legend"])
    handles, labels = axs[0].get_legend_handles_labels()
    _legend(
        fig,
        [*handles, *shades],
        [*labels, *(h.get_label() for h in shades)],
        loc="outside right upper",
        title=legend_title,
        fontsize=FONT_MIN["legend"],
        title_fontsize=FONT_MIN["legend"],
    )
    add_panel_letters(axs)
    if title:
        fig.suptitle(title, fontsize=FONT_MIN["title"])
    return fig, axs


# --------------------------------------------------------------------------- the default against the matched mode (notebook 2)
# Four curves that often lie on top of each other, told apart by width, colour and dash at once: the default a wide pale
# blue band underneath, the matched mode a narrower opaque green line on it, A (the default with one option at
# fake_spectra's value) dashed orange and B (the matched mode with that option back at the default's) dotted purple, thin, on
# top. The residuals are points in the colour (and with the marker) of their curve, so they need no legend of their own.
SWITCH_STYLES = {
    "default": dict(
        color=CODE_MODES["default"]["color"], ls="-", lw=7.0, alpha=0.35, marker="o", ms=3.5, label="SkewerJAX default (stream)"
    ),
    "matched": dict(
        color=CODE_MODES["matched"]["color"],
        ls="-",
        lw=3.0,
        alpha=0.9,
        marker="s",
        ms=3.5,
        label="SkewerJAX matched (fake_spectra)",
    ),
    "A": dict(color="#EE7733", ls=(0, (6, 3)), lw=2.0, alpha=1.0, marker="o", ms=3.5, label="A: default + switch"),
    "B": dict(color=PALETTE["purple"], ls=(0, (1.2, 1.6)), lw=2.6, alpha=1.0, marker="^", ms=4.0, label="B: matched − switch"),
}
SWITCH_BANDS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)  # the shaded |difference| < band of the residual panels
_SWITCH_ROWS = {  # quantity: (top label, residual label, the value of a curve)
    "tau": (LABELS["tau"], r"$(\tau_{\rm ref} - \tau)\,/\,\tau_{\rm ref}$", lambda c: np.asarray(c["tau"], dtype=np.float64)),
    "F": (LABELS["F"], r"$F_{\rm ref} - F$", lambda c: np.exp(-np.asarray(c["tau"], dtype=np.float64))),
    "n": (LABELS["n"], r"$(n_{\rm ref} - n)\,/\,n_{\rm ref}$", lambda c: np.asarray(c["n"], dtype=np.float64)),
}


def plot_switch(
    x,
    curves: dict,
    residuals=(),
    *,
    rows=("tau", "F"),
    weak: bool = False,
    xlabel=None,
    bands=SWITCH_BANDS,
    max_limit: float = 1e3,
    log_decades: float = 8.0,
    title=None,
    figsize=None,
):
    """Calculations of one line on the same pixels ``x`` (v [km/s], or y [cMpc] for ``n``), and their differences
    (notebooks 2 and 3). For each quantity of ``rows``, a panel of the curves and a panel of the differences: tau
    and n on log axes (down to the smallest value in view, at most ``log_decades`` below the largest), F (with ``weak``,
    1 - F on a log axis, for a line whose F is 1 to many digits); the differences, at every pixel, are the relative
    (ref - y) / ref for tau and n (``relative_to_reference``: none where ref = 0) and F_ref - F, on a symmetric-log axis
    with |difference| below each of ``bands`` shaded (nested, darker towards 0), as points, nothing in between, in the
    colour of their curve. The legend, of the curves only, is inside the first panel, in room left above the curves.

    curves : {key: dict(tau=(N,) or n=(N,), style=a key of ``SWITCH_STYLES`` (default: the key), optional label,
        color...)}: drawn in this order, as their pixels. residuals : [(key, reference key)], each drawn as the points of
        ``key``'s style. Returns (fig, axs (2 len(rows),))."""
    x = np.asarray(x, dtype=np.float64)
    for q in rows:
        if q not in _SWITCH_ROWS:
            raise ValueError(f"rows must be among {tuple(_SWITCH_ROWS)}, got {q!r}.")
    styled = {}
    for key, c in curves.items():
        base = SWITCH_STYLES.get(c.get("style", key))
        if base is None:
            raise ValueError(
                f"curve {key!r}: style must be a key of SWITCH_STYLES {tuple(SWITCH_STYLES)}, got {c.get('style', key)!r}."
            )
        styled[key] = {**base, **c}
    for a, b in residuals:
        missing = [k for k in (a, b) if k not in styled]
        if missing:
            raise ValueError(f"residual of unknown curves {missing}: the curves are {list(styled)}.")
    heights = [h for _ in rows for h in (1.6, 1.15)]
    fig, axs = plt.subplots(
        len(heights),
        1,
        figsize=figsize or (20, 3.0 * sum(heights)),
        layout="constrained",
        sharex=True,
        gridspec_kw=dict(height_ratios=heights),
    )
    for i, q in enumerate(rows):
        top_ax, res_ax = axs[2 * i], axs[2 * i + 1]
        top_label, res_label, value = _SWITCH_ROWS[q]
        one_minus = q == "F" and weak
        shown = []
        for k, (key, c) in enumerate(styled.items()):
            y = -np.expm1(-np.asarray(c["tau"], dtype=np.float64)) if one_minus else value(c)
            top_ax.plot(
                x,
                np.where(y > 0, y, np.nan) if (q != "F" or one_minus) else y,
                color=c["color"],
                ls=c["ls"],
                lw=c["lw"],
                alpha=c["alpha"],
                drawstyle="steps-mid",
                zorder=2 + k / len(styled),
                label=c["label"],
            )
            shown.append(y[y > 0])
        if q != "F" or one_minus:
            top_ax.set_yscale("log")
            pos = np.concatenate(shown)
            if pos.size:
                lo, hi = max(pos.min() / 3.0, pos.max() * 10.0**-log_decades), pos.max() * 3.0
                room = 0.45 if i == 0 else 0.05  # the first panel keeps the top quarter or so for the legend
                top_ax.set_ylim(lo, hi * (hi / lo) ** room)
        else:
            top_ax.set_ylim(-0.03, 1.4 if i == 0 else 1.03)
            top_ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        top_ax.set_ylabel(r"$1 - F$" if one_minus else top_label)
        worst = 0.0
        for k, (a, b) in enumerate(residuals):
            ya, yb = value(styled[a]), value(styled[b])
            d = yb - ya if q == "F" else relative_to_reference(ya, yb)
            if np.any(np.isfinite(d)):
                worst = max(worst, float(np.nanmax(np.abs(d))))
            c = styled[a]
            res_ax.plot(
                x,
                np.clip(d, -max_limit, max_limit),
                ls="none",
                marker=c["marker"],
                ms=c["ms"],
                mew=0,
                color=c["color"],
                alpha=max(c["alpha"], 0.8),
                zorder=3 + k,
            )
        if q == "F":
            ref_tau = max((np.asarray(styled[b]["tau"], dtype=np.float64).max() for _, b in residuals), default=1.0)
            linthresh = max(1e-7 * float(-np.expm1(-ref_tau)), 1e-16) if weak else 1e-7
        else:
            linthresh = 1e-7
        _banded_residual_axis(res_ax, worst, linthresh, bands, max_limit)
        res_ax.set_ylabel(res_label)
    axs[-1].set_xlim(x[0] - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[1] - x[0]))
    axs[-1].set_xlabel(xlabel or (LABELS["y"] if rows[0] == "n" else LABELS["v"]))
    ncols = len(styled) if len(styled) <= 4 else 3  # more than 4 curves (both versions of fake_spectra): two rows
    legend = _legend(axs[0], loc="upper right", ncols=ncols, fontsize=FONT_MIN["legend"], handlelength=3.5)
    for handle in legend.legend_handles:  # as in the panel, at least thick enough to tell the colour and the dash
        handle.set_linewidth(max(handle.get_linewidth(), 2.5))
    add_panel_letters(axs)
    if title:
        fig.suptitle(title, fontsize=FONT_MIN["title"])
    return fig, axs


# --------------------------------------------------------------------------- notebooks 4 and 5: the sweeps (``sweeps``)
# One colour, marker and line style per setup, the same in every figure of both notebooks; one colour per stage.
SWEEP_SETUP_STYLES = {
    "fake_spectra": dict(color=PALETTE["grey"], marker="s", ls="-", lw=2.8, name="fake_spectra"),
    "skewerjax_cpu": dict(color=PALETTE["blue"], marker="o", ls="-", lw=2.2, name="SkewerJAX, CPU"),
    "skewerjax_gpu": dict(color=PALETTE["green"], marker="^", ls="--", lw=2.2, name="SkewerJAX, GPU"),
}
SWEEP_STAGE_COLORS = {
    "setup": PALETTE["grey"],
    "io": PALETTE["yellow"],
    "selection": PALETTE["green"],
    "physics": PALETTE["purple"],
    "store": PALETTE["blue"],
    "crossings": PALETTE["cyan"],
    "engine": PALETTE["red"],
    "output": "#882255",
    "tiles": "#EE7733",
}
SWEEP_STAGE_LABELS = {
    "setup": "set-up",
    "io": "I/O",
    "selection": "cell selection",
    "physics": "gas physics",
    "store": "store assembly (SkewerJAX)",
    "crossings": "crossings and contributions (SkewerJAX, host: exposed)",
    "engine": r"engine: the $\tau$ sum (fake_spectra: with its search)",
    "output": r"$\tau$ to the output, Si III's ion fraction (fake_spectra: the rest of get_tau)",
    "tiles": r"tiles: crossings, contributions and the $\tau$ sum (SkewerJAX)",
}
SWEEP_STAGE_SHORT = {
    "setup": "set-up",
    "io": "I/O",
    "selection": "cell selection",
    "physics": "gas physics",
    "store": "store assembly",
    "crossings": "crossings and contributions",
    "engine": r"$\tau$ sum",
    "output": r"$\tau$ to the output, ion fraction",
    "tiles": "tiles",
}
GPU_HATCH = "///"
"""The hatching of what runs on the GPU (``sweeps.on_gpu``); every other bar and point ran on the host's CPU."""
MEMORY_STAGE_COLORS = {
    "setup": PALETTE["grey"],
    "read": PALETTE["yellow"],
    "assembly": PALETTE["blue"],
    "engine": PALETTE["red"],
    "other": PALETTE["purple"],
}
MEMORY_STAGE_LABELS = {
    "setup": "set-up",
    "read": "reading and gas physics (SkewerJAX: the pass)",
    "assembly": "store assembly",
    "engine": "engine (SkewerJAX: the tiles)",
    "other": "other",
}
_MEMORY_GROUP_TICKS = {
    "setup": "set-up",
    "read": "reading, gas physics\n(SkewerJAX: the pass)",
    "assembly": "store\nassembly",
    "engine": "engine\n(SkewerJAX: the tiles)",
    "other": "other",
    "GPU": "GPU device\nmemory (NVML)",
}


TIME_MARKS = ((60.0, "1 min"), (3600.0, "1 h"), (86400.0, "1 day"), (604800.0, "1 week"))
"""The reference times drawn on the time axes of the sweep figures (``time_marks``)."""


def time_marks(ax, axis: str = "y", labels: bool = True):
    """Dashed grey lines at the times of ``TIME_MARKS`` (1 min, 1 h, 1 day, 1 week) on the time axis ``axis`` ("x" or
    "y", in seconds) of ``ax``: only those within its current limits, the limits kept. With ``labels``, their names on
    a secondary axis outside the panel (right for "y", top for "x"), clear of the curves and the legends. Call it once
    the limits are final."""
    lim = ax.get_ylim() if axis == "y" else ax.get_xlim()
    lo, hi = min(lim), max(lim)
    marks = [(t, lab) for t, lab in TIME_MARKS if lo < t < hi]
    for t, _ in marks:
        (ax.axhline if axis == "y" else ax.axvline)(t, color=DIM, ls="--", lw=1.1, alpha=0.8, zorder=0.6)
    if axis == "y":
        ax.set_ylim(lim)
    else:
        ax.set_xlim(lim)
    if labels and marks:
        sec = ax.secondary_yaxis("right") if axis == "y" else ax.secondary_xaxis("top")
        sax = sec.yaxis if axis == "y" else sec.xaxis
        sax.set_major_locator(mpl.ticker.FixedLocator([t for t, _ in marks]))
        sax.set_major_formatter(mpl.ticker.FixedFormatter([lab for _, lab in marks]))
        sax.set_minor_locator(mpl.ticker.NullLocator())
        sec.tick_params(colors=DIM, labelsize=FONT_MIN["legend"] - 2, length=4, direction="in")


def _setup_name(setup: str) -> str:
    return SWEEP_SETUP_STYLES[setup]["name"]


def _keep_corner_free(ax):
    """Invisible rectangles in the panel letter's corner, which ``loc="best"`` legends then avoid."""
    for _ in range(25):
        ax.add_patch(mpl.patches.Rectangle((0.0, 0.86), 0.14, 0.14, transform=ax.transAxes, fill=False, lw=0, alpha=0))


def _gpu_patch():
    return mpl.patches.Patch(
        facecolor="none",
        edgecolor=FG,
        hatch=GPU_HATCH,
        lw=0.0,
        label=r"hatched: the $\tau$ sum, its kernels on the GPU (its host part included; every other stage: the host's CPU)",
    )


def plot_sweep_stages(rows: list, *, figsize=None):
    """Where the time goes, one row per configuration of a sweep (notebook 5; ``campaign.rows``): (a) the wall time
    of each setup stacked by stage (``sweeps.COMMON_STAGES``) on a time axis shared by every row, the stages that ran on
    the GPU hatched, and after each bar its total, its JIT warm-up and its speed-up over fake_spectra; (b) each stage's
    share. A setup without a record says why. Returns (fig, axs (n, 2))."""
    from skewerjax_fs.sweeps import COMMON_STAGES, SETUPS, compile_seconds, on_gpu

    n = len(rows)
    fig, axs = plt.subplots(
        n,
        2,
        figsize=figsize or (22, 1.6 + 2.5 * n),
        squeeze=False,
        layout="constrained",
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )
    for r in range(1, n):
        axs[r, 0].sharex(axs[0, 0])
    tot_all = [sum(rec["stages"].values()) for row in rows for rec in row["records"].values()]
    top = max(tot_all) if tot_all else 1.0
    seen, any_gpu = set(), False
    for r, row in enumerate(rows):
        recs = row["records"]
        names = [_setup_name(s) for s in SETUPS]
        tot = {s: sum(recs[s]["stages"].values()) for s in recs}
        ref = tot.get("fake_spectra")
        for i, setup in enumerate(SETUPS):
            for c, frac in ((0, False), (1, True)):
                ax = axs[r, c]
                if setup not in recs:
                    ax.text(
                        0.01 * (100 if frac else top),
                        i,
                        f" {row['missing'].get(setup, 'pending').replace('_', ' ')}",
                        va="center",
                        ha="left",
                        fontsize=FONT_MIN["legend"],
                        color=DIM,
                    )
                    continue
                st = recs[setup]["stages"]
                left = 0.0
                for k in COMMON_STAGES:
                    w = st.get(k, 0.0) * (100.0 / tot[setup] if frac else 1.0)
                    if w <= 0:
                        continue
                    lab = SWEEP_STAGE_LABELS[k]
                    ax.barh(
                        i, w, left=left, color=SWEEP_STAGE_COLORS[k], edgecolor=BG, lw=0.5, label=None if lab in seen else lab
                    )
                    if on_gpu(setup, k):
                        ax.barh(i, w, left=left, facecolor="none", edgecolor=FG, hatch=GPU_HATCH, lw=0.0)
                        any_gpu = True
                    seen.add(lab)
                    left += w
                if not frac:
                    jit = recs[setup].get("jit_s")  # the first campaign: a warm-up apart
                    comp = compile_seconds(recs[setup])  # this campaign: compiling inside the run
                    extra = f" (+{jit:.2g} s JIT)" if jit else (f" (incl. {comp:.2g} s compiling)" if comp else "")
                    speed = "" if setup == "fake_spectra" or ref is None else f": {ref / tot[setup]:.3g}x faster"
                    ax.text(
                        left,
                        i,
                        f" {_fmt_s(tot[setup])}" + extra + speed,
                        va="center",
                        ha="left",
                        fontsize=FONT_MIN["legend"],
                    )
        axs[r, 1].set_xlim(0.0, 100.0)
        for c in range(2):
            axs[r, c].set_yticks(range(len(SETUPS)), names if c == 0 else [""] * len(SETUPS), fontsize=FONT_MIN["legend"])
            axs[r, c].set_ylim(len(SETUPS) - 0.5, -0.5)
            axs[r, c].set_xlabel("")
            if r < n - 1 and c == 0:
                axs[r, c].tick_params(labelbottom=False)
        axs[r, 0].set_title(row["label"], loc="left", fontsize=FONT_MIN["title"])
    axs[0, 0].set_xlim(0.0, 1.3 * top)
    for r in range(n):
        time_marks(axs[r, 0], "x", labels=r == 0)
    axs[-1, 0].set_xlabel("wall time of the run [s]")
    axs[-1, 1].set_xlabel("share of the run [%]")
    handles, labels = [], []
    for r in range(n):
        h, lab = axs[r, 0].get_legend_handles_labels()
        handles, labels = handles + h, labels + lab
    order = [SWEEP_STAGE_LABELS[k] for k in COMMON_STAGES if SWEEP_STAGE_LABELS[k] in labels]
    hl = dict(zip(labels, handles))
    hs, labs = [hl[k] for k in order], list(order)
    if any_gpu:
        g = _gpu_patch()
        hs, labs = hs + [g], labs + [g.get_label()]
    fig.legend(hs, labs, loc="outside lower center", ncol=3, frameon=False, fontsize=FONT_MIN["legend"])
    return fig, axs


def _log_slope_label(x, y, last: int = 3) -> str:
    """The slope of log y against log x over the ``last`` largest x (the asymptotic behaviour; a slope over a whole
    sweep would average a flat start and a steep end), for a legend."""
    from skewerjax_fs.measure import fit_slope

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    k = fit_slope(x[ok][-last:], y[ok][-last:])
    return "" if np.isnan(k) else f" (slope {k:.2f})"


def _series(rows, setup, f) -> np.ndarray:
    return np.array([f(row["records"][setup]) if setup in row["records"] else np.nan for row in rows], dtype=float)


def _stage_line(ax, x, y, stage, setup, label, gpu: bool, ms=6):
    """One stage against the sweep's parameter: solid with circles on the host's CPU, dashed with triangles on the GPU."""
    ax.plot(
        x,
        np.where(y > 0, y, np.nan),
        color=SWEEP_STAGE_COLORS[stage],
        marker="^" if gpu else "o",
        ms=ms + (1 if gpu else 0),
        ls="--" if gpu else "-",
        lw=2.0,
        label=label + (" (on the GPU)" if gpu else ""),
    )


def _spread_bars(ax, x, rows, setup, key: str, scale: float = 1.0):
    """The (min, max) over a configuration's runs along the axes (``sweeps.aggregate``'s ``spread[key]``) as error bars
    on its mean, in the setup's colour; nothing where a single run is there."""
    lo = _series(rows, setup, lambda r: r["spread"][key][0] if r.get("n_runs", 1) > 1 else np.nan) / scale
    hi = _series(rows, setup, lambda r: r["spread"][key][1] if r.get("n_runs", 1) > 1 else np.nan) / scale
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.vlines(x[ok], lo[ok], hi[ok], color=SWEEP_SETUP_STYLES[setup]["color"], lw=6.0, alpha=0.35, zorder=1)


def _share_y(axes):
    for ax in axes[1:]:
        ax.sharey(axes[0])


def _room_below(axes, decades: float):
    """The shared log axis of ``axes`` from ``decades`` below their lowest point to twice their highest: room for a
    legend in the lower corner, clear of the curves."""
    v = np.concatenate([np.asarray(ln.get_ydata(), float) for ax in axes for ln in ax.get_lines()] or [np.ones(1)])
    v = v[np.isfinite(v) & (v > 0)]
    if v.size:
        axes[0].set_ylim(v.min() / 10**decades, v.max() * 2.0)


def _plain_log_ticks(ax):
    f = mpl.ticker.FuncFormatter(lambda y, _: f"{y:g}")
    ax.yaxis.set_major_formatter(f)
    ax.yaxis.set_minor_formatter(f)


def _row_ticks(axes, rows, ticks: bool):
    """The sweep's own tick labels (``row["tick"]``, e.g. the CPU sets) at its points, on a log axis."""
    if not ticks:
        return
    x = [float(r["x"]) for r in rows]
    for ax in axes:
        ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(x))
        ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter([r.get("tick", "") for r in rows]))
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def plot_sweep_scaling(rows: list, *, xlabel: str, per: str = "skewer", per_value=None, ticks: bool = False, figsize=(22, 13)):
    """How each stage and the total scale along a sweep (notebook 5): (a)-(c) one panel per setup on a shared time axis,
    every stage of ``sweeps.COMMON_STAGES`` (above 1 % of the total somewhere) and the total against the sweep's
    parameter, log-log, with the slope of each, the stage on the GPU dashed with triangles, and in (b), (c) fake_spectra's
    total as a wide grey line for reference; (d) the totals of the three
    setups, the min-max over the runs along the axes as bars (``sweeps.aggregate``); (e) the speed-ups of SkewerJAX over
    fake_spectra; (f) the total per unit (``per``, its amount ``per_value(row)``; default the parameter itself, e.g. per
    skewer). ``ticks``: label the points with the rows' own ticks (``row["tick"]``). Returns (fig, axs (2, 3))."""
    from skewerjax_fs.sweeps import COMMON_STAGES, SETUPS, on_gpu

    x = np.array([row["x"] for row in rows], dtype=float)
    unit = x if per_value is None else np.array([float(per_value(row)) for row in rows])
    fig, axs = plt.subplots(2, 3, figsize=figsize, layout="constrained", sharex=True)
    panels = list(axs.ravel())
    _share_y(panels[:3])
    for ax in panels:
        _keep_corner_free(ax)
    tot = {s: _series(rows, s, lambda r: sum(r["stages"].values())) for s in SETUPS}
    for ax, setup in zip(panels[:3], SETUPS):
        if setup != "fake_spectra":  # fake_spectra's total for reference
            ax.plot(
                x,
                tot["fake_spectra"],
                color=PALETTE["grey"],
                lw=5.0,
                alpha=0.6,
                solid_capstyle="round",
                label="fake_spectra: total",
            )
        for k in COMMON_STAGES:
            y = _series(rows, setup, lambda r, k=k: r["stages"].get(k, 0.0))
            if not np.any(y > 0.01 * np.nanmax(tot[setup], initial=0)):
                continue
            _stage_line(ax, x, y, k, setup, SWEEP_STAGE_SHORT[k] + _log_slope_label(x, y), on_gpu(setup, k))
        ax.plot(x, tot[setup], color=FG, lw=3.0, marker="D", ms=7, label="total" + _log_slope_label(x, tot[setup]))
        ax.set_title(_setup_name(setup), fontsize=FONT_MIN["title"])
    for ax in panels[:3]:
        ax.set_yscale("log")
        _legend(ax, loc="lower right", fontsize=FONT_MIN["legend"] - 1)
    _room_below(panels[:3], 3.0)
    for setup in SETUPS:
        st = SWEEP_SETUP_STYLES[setup]
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=8)
        panels[3].plot(x, tot[setup], label=st["name"] + _log_slope_label(x, tot[setup]), **kw)
        _spread_bars(panels[3], x, rows, setup, "wall")
        panels[5].plot(x, tot[setup] / unit, label=st["name"], **kw)
        if setup != "fake_spectra":
            panels[4].plot(x, tot["fake_spectra"] / tot[setup], label=st["name"], **kw)
    panels[3].set_title("total", fontsize=FONT_MIN["title"])
    panels[4].set_title("speed-up over fake_spectra (> 1: faster)", fontsize=FONT_MIN["title"])
    panels[4].axhline(1.0, color=DIM, lw=1.2)
    panels[5].set_title(f"total per {per}", fontsize=FONT_MIN["title"])
    for ax in panels[3:]:
        _legend(ax, loc="best", fontsize=FONT_MIN["legend"])
    for k, ax in enumerate(panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel if k >= 3 else "")
        ax.set_ylabel({4: "speed-up", 5: f"wall time per {per} [s]"}.get(k, "wall time [s]"))
    _plain_log_ticks(panels[4])
    for k in (0, 1, 2, 3, 5):  # every time axis (not the speed-ups)
        time_marks(panels[k], "y")
    _row_ticks(panels, rows, ticks)
    add_panel_letters(panels)
    return fig, axs


def plot_sweep_cpu(rows: list, *, xlabel: str, threads=32, ticks: bool = False, figsize=(22, 13)):
    """The machine time along a sweep (notebook 5): the CPU time of each process (user + system, summed over its
    threads; ``sweeps.cpu_stages``), in the layout of ``plot_sweep_scaling``. (a)-(c) one panel per setup on a shared
    axis: every stage of ``sweeps.CPU_STAGES``, the total, and ``threads`` x the wall time (the machine the run held,
    dotted); for the GPU setup, the wall time of the tau sum (dashed triangles: the host's planning and packing and the
    GPU's kernels, ``sweeps.gpu_seconds``), whose kernels are not CPU time;
    (d) the total CPU time of the three setups, with the min-max over the runs along the axes; (e) fake_spectra's CPU time over SkewerJAX's (> 1: SkewerJAX uses less);
    (f) the cores busy on average, CPU time over wall time, out of ``threads`` (a number, or "rows": each row's own,
    ``sweeps.threads_of``, for the CPU sweep). ``ticks``: the rows' own tick labels. Returns (fig, axs (2, 3))."""
    from skewerjax_fs.sweeps import CPU_STAGES, SETUPS, cpu_stages, gpu_seconds, threads_of

    x = np.array([row["x"] for row in rows], dtype=float)
    if threads == "rows":
        thr = np.array([threads_of(next(iter(row["records"].values()))) if row["records"] else np.nan for row in rows], float)
    else:
        thr = np.full(x.size, float(threads))
    tmax = float(np.nanmax(thr)) if thr.size else 32.0
    fig, axs = plt.subplots(2, 3, figsize=figsize, layout="constrained", sharex=True)
    panels = list(axs.ravel())
    _share_y(panels[:3])
    for ax in panels:
        _keep_corner_free(ax)
    cpu = {s: _series(rows, s, lambda r: r["cpu_s"]) for s in SETUPS}
    wall = {s: _series(rows, s, lambda r: sum(r["stages"].values())) for s in SETUPS}
    for ax, setup in zip(panels[:3], SETUPS):
        for k in CPU_STAGES:
            y = _series(rows, setup, lambda r, k=k: cpu_stages(r).get(k, 0.0))
            if not np.any(y > 0.01 * np.nanmax(cpu[setup], initial=0)):
                continue
            _stage_line(ax, x, y, k, setup, SWEEP_STAGE_SHORT[k] + _log_slope_label(x, y), False)
        if setup == "skewerjax_gpu":
            g = _series(rows, setup, lambda r: gpu_seconds(r) or np.nan)
            _stage_line(ax, x, g, "engine", setup, r"$\tau$ sum, wall time (host and GPU)" + _log_slope_label(x, g), True)
        ax.plot(x, cpu[setup], color=FG, lw=3.0, marker="D", ms=7, label="total CPU time" + _log_slope_label(x, cpu[setup]))
        ax.plot(
            x,
            thr * wall[setup],
            color=FG,
            lw=1.8,
            ls=":",
            label=("threads" if threads == "rows" else f"{threads:g}") + " x the wall time",
        )
        ax.set_title(_setup_name(setup), fontsize=FONT_MIN["title"])
    for setup in SETUPS:
        st = SWEEP_SETUP_STYLES[setup]
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=8)
        panels[3].plot(x, cpu[setup], label=st["name"] + _log_slope_label(x, cpu[setup]), **kw)
        _spread_bars(panels[3], x, rows, setup, "cpu_s")
        panels[5].plot(x, cpu[setup] / wall[setup], label=st["name"], **kw)
        if setup != "fake_spectra":
            panels[4].plot(x, cpu[setup] / cpu["fake_spectra"], label=st["name"], **kw)
    panels[3].set_title("total CPU time", fontsize=FONT_MIN["title"])
    panels[4].set_title("CPU time, SkewerJAX / fake_spectra\n(> 1: SkewerJAX uses more)", fontsize=FONT_MIN["title"])
    panels[4].axhline(1.0, color=DIM, lw=1.2)
    panels[5].set_title("cores busy on average:\nCPU time / wall time", fontsize=FONT_MIN["title"])
    if threads == "rows":
        panels[5].plot(x, thr, color=DIM, lw=1.4, ls="-.", marker="_", ms=14, label="the threads of the set")
    else:
        panels[5].axhline(threads, color=DIM, lw=1.2, ls="-.")
        panels[5].text(x[0], threads, f" {threads:g} threads", va="bottom", ha="left", color=DIM, fontsize=FONT_MIN["legend"])
    for k, ax in enumerate(panels):
        ax.set_xscale("log")
        if k != 5:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel if k >= 3 else "")
        ax.set_ylabel({4: "ratio", 5: "cores"}.get(k, "CPU time [core-s]"))
    _room_below(panels[:3], 4.5)  # (c)'s eight entries under its lowest points
    for k, ax in enumerate(panels):
        _legend(ax, loc="lower right" if k <= 3 else "best", fontsize=FONT_MIN["legend"] - (1 if k < 3 else 0))
    _plain_log_ticks(panels[4])
    panels[5].set_ylim(0.0, tmax * 1.15)
    _row_ticks(panels, rows, ticks)
    add_panel_letters(panels)
    return fig, axs


def plot_sweep_threads(rows: list, *, figsize=(22, 13)):
    """How each setup scales with the CPUs it is given (notebook 5, sweep D; ``campaign.rows(records, "D")``, x = the
    threads of the set, labelled by the set): (a)-(c) one panel per setup, the wall time of every stage of
    ``sweeps.COMMON_STAGES`` (above 1 % of the total somewhere) and the total, with the ideal scaling of the total from the
    smallest set (time x threads_0 / threads, dotted); (d) the totals of the three setups with the min-max over the runs
    along the axes; (e) the speed-up of each setup over its own smallest set, against the ideal (threads / threads_0) and
    the ideal by physical cores (cores / cores_0: a hyperthread is not a core); (f) SkewerJAX's speed-up over fake_spectra
    on each set. Returns (fig, axs (2, 3))."""
    from skewerjax_fs.campaign import CPU_SETS
    from skewerjax_fs.sweeps import COMMON_STAGES, SETUPS, on_gpu

    x = np.array([row["x"] for row in rows], dtype=float)
    cores = np.array([CPU_SETS.get(row.get("cpus"), {}).get("cores", np.nan) for row in rows], dtype=float)
    fig, axs = plt.subplots(2, 3, figsize=figsize, layout="constrained", sharex=True)
    panels = list(axs.ravel())
    _share_y(panels[:3])
    for ax in panels:
        _keep_corner_free(ax)
    tot = {s: _series(rows, s, lambda r: sum(r["stages"].values())) for s in SETUPS}
    for ax, setup in zip(panels[:3], SETUPS):
        for k in COMMON_STAGES:
            y = _series(rows, setup, lambda r, k=k: r["stages"].get(k, 0.0))
            if not np.any(y > 0.01 * np.nanmax(tot[setup], initial=0)):
                continue
            _stage_line(ax, x, y, k, setup, SWEEP_STAGE_SHORT[k] + _log_slope_label(x, y, last=len(x)), on_gpu(setup, k))
        ax.plot(x, tot[setup], color=FG, lw=3.0, marker="D", ms=7, label="total" + _log_slope_label(x, tot[setup], last=len(x)))
        if np.isfinite(tot[setup][0]):
            ax.plot(x, tot[setup][0] * x[0] / x, color=FG, lw=1.6, ls=":", label=f"ideal from {rows[0].get('cpus')}: x threads")
        ax.set_title(_setup_name(setup), fontsize=FONT_MIN["title"])
        ax.set_yscale("log")
        _legend(ax, loc="lower left", fontsize=FONT_MIN["legend"] - 1)
    _room_below(panels[:3], 2.0)
    for setup in SETUPS:
        st = SWEEP_SETUP_STYLES[setup]
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=8)
        panels[3].plot(x, tot[setup], label=st["name"], **kw)
        _spread_bars(panels[3], x, rows, setup, "wall")
        panels[4].plot(x, tot[setup][0] / tot[setup], label=st["name"], **kw)
        if setup != "fake_spectra":
            panels[5].plot(x, tot["fake_spectra"] / tot[setup], label=st["name"], **kw)
    panels[4].plot(x, x / x[0], color=FG, ls=":", lw=1.6, label="ideal: x threads")
    if np.all(np.isfinite(cores)):
        panels[4].plot(x, cores / cores[0], color=DIM, ls="--", lw=1.6, label="ideal: x physical cores")
    panels[3].set_title("total", fontsize=FONT_MIN["title"])
    panels[4].set_title(f"speed-up over its own {rows[0].get('cpus')} run", fontsize=FONT_MIN["title"])
    panels[5].set_title("speed-up over fake_spectra (> 1: faster)", fontsize=FONT_MIN["title"])
    panels[5].axhline(1.0, color=DIM, lw=1.2)
    for ax in panels[3:]:
        _legend(ax, loc="best", fontsize=FONT_MIN["legend"])
    for k, ax in enumerate(panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(
            "CPU set (" + ", ".join(f"{CPU_SETS[r['cpus']]['threads']}" for r in rows if r.get("cpus") in CPU_SETS) + " threads)"
            if k >= 3
            else ""
        )
        ax.set_ylabel({4: "speed-up", 5: "speed-up"}.get(k, "wall time [s]"))
    for k in (4, 5):
        _plain_log_ticks(panels[k])
    for k in (0, 1, 2, 3):
        time_marks(panels[k], "y")
    _row_ticks(panels, rows, True)
    add_panel_letters(panels)
    return fig, axs


def plot_line_sets(rows_by_lines: dict, *, xlabel: str, ticks: bool = False, figsize=(22, 7.5)):
    """Lyα alone against Lyα + Si III along a sweep (notebook 5; ``rows_by_lines`` {line set: ``campaign.rows``}): (a) the
    total of every setup for each line set (solid: both lines, dashed: Lyα); (b) what the second line costs each setup,
    total(Lyα + Si III) / total(Lyα); (c) SkewerJAX's speed-up over fake_spectra for each line set. Returns (fig, axs (3,))."""
    from skewerjax_fs.sweeps import LINE_SETS, SETUPS

    keys = [k for k in ("lya_si3", "lya") if k in rows_by_lines and rows_by_lines[k]]
    if len(keys) < 2:
        raise ValueError("both line sets are needed (Lyα and Lyα + Si III)")
    fig, axs = plt.subplots(1, 3, figsize=figsize, layout="constrained", sharex=True)
    ls_of = {"lya_si3": "-", "lya": "--"}
    common = sorted(set(r["x"] for r in rows_by_lines[keys[0]]) & set(r["x"] for r in rows_by_lines[keys[1]]))
    pick = {k: [r for r in rows_by_lines[k] if r["x"] in common] for k in keys}
    x = np.array(common, dtype=float)
    tot = {k: {s: _series(pick[k], s, lambda r: sum(r["stages"].values())) for s in SETUPS} for k in keys}
    for setup in SETUPS:
        st = SWEEP_SETUP_STYLES[setup]
        for k in keys:
            axs[0].plot(
                x,
                tot[k][setup],
                color=st["color"],
                marker=st["marker"],
                ls=ls_of[k],
                lw=2.2,
                ms=7,
                label=f"{st['name']}: {LINE_SETS[k]['name']}",
            )
        axs[1].plot(
            x,
            tot["lya_si3"][setup] / tot["lya"][setup],
            color=st["color"],
            marker=st["marker"],
            ls="-",
            lw=2.2,
            ms=8,
            label=st["name"],
        )
        if setup != "fake_spectra":
            for k in keys:
                axs[2].plot(
                    x,
                    tot[k]["fake_spectra"] / tot[k][setup],
                    color=st["color"],
                    marker=st["marker"],
                    ls=ls_of[k],
                    lw=2.2,
                    ms=8,
                    label=f"{st['name']}: {LINE_SETS[k]['name']}",
                )
    axs[0].set_title("total", fontsize=FONT_MIN["title"])
    axs[1].set_title("the second line: total(Lyα + Si III) / total(Lyα)", fontsize=FONT_MIN["title"])
    axs[1].axhline(1.0, color=DIM, lw=1.2)
    axs[1].axhline(2.0, color=DIM, lw=1.2, ls=":")
    r = np.concatenate([tot["lya_si3"][s] / tot["lya"][s] for s in SETUPS])
    top = max(2.3, float(np.nanmax(r)) * 1.08) if np.any(np.isfinite(r)) else 2.3
    axs[1].set_ylim(0.9, top)
    axs[1].text(x[-1], 2.0, "2: a second full run ", va="bottom", ha="right", color=DIM, fontsize=FONT_MIN["legend"])
    axs[2].set_title("speed-up over fake_spectra", fontsize=FONT_MIN["title"])
    axs[2].axhline(1.0, color=DIM, lw=1.2)
    for k, ax in enumerate(axs):
        ax.set_xscale("log")
        if k != 1:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel({0: "wall time [s]", 1: "ratio", 2: "speed-up"}[k])
        _legend(ax, loc="best", fontsize=FONT_MIN["legend"] - 1)
    _plain_log_ticks(axs[2])
    time_marks(axs[0], "y")
    _row_ticks(axs, pick[keys[0]], ticks)
    add_panel_letters(list(axs))
    return fig, axs


def plot_fs_versions(
    rows_ref: list, rows_new: list, *, xlabel: str, names=("ref", "new"), ticks: bool = False, figsize=(22, 7.5)
):
    """fake_spectra measured with two of its versions along a sweep (notebooks 4 and 5; ``campaign.rows`` of
    ``campaign.load_campaign(version)`` for each, the SkewerJAX setups the same records in both): (a) the total of every
    setup, fake_spectra with each version (``names[0]``, the reference, dashed; ``names[1]`` solid); (b) SkewerJAX's
    speed-up over fake_spectra with each version; (c) the peak anonymous memory, fake_spectra with each version.
    Returns (fig, axs (3,))."""
    from skewerjax_fs.sweeps import SETUPS

    a, b = names
    common = sorted(set(r["x"] for r in rows_ref) & set(r["x"] for r in rows_new))
    if not common:
        raise ValueError("no configuration measured with both versions")
    pick = {k: [r for r in rows if r["x"] in common] for k, rows in ((a, rows_ref), (b, rows_new))}
    x = np.array(common, dtype=float)
    total = lambda r: sum(r["stages"].values())  # noqa: E731
    peak = lambda r: r["peak"]["anon_GB"]  # noqa: E731
    fig, axs = plt.subplots(1, 3, figsize=figsize, layout="constrained", sharex=True)
    fs = SWEEP_SETUP_STYLES["fake_spectra"]
    for k, ls in ((a, "--"), (b, "-")):
        for ax, f in ((axs[0], total), (axs[2], peak)):
            ax.plot(
                x,
                _series(pick[k], "fake_spectra", f),
                color=fs["color"],
                marker=fs["marker"],
                ls=ls,
                lw=2.8,
                ms=8,
                label=f"fake_spectra {k}",
            )
    for setup in SETUPS[1:]:
        st = SWEEP_SETUP_STYLES[setup]
        for ax, f in ((axs[0], total), (axs[2], peak)):
            ax.plot(x, _series(pick[b], setup, f), color=st["color"], marker=st["marker"], ls="-", lw=2.2, ms=7, label=st["name"])
        for k, ls in ((a, "--"), (b, "-")):
            axs[1].plot(
                x,
                _series(pick[k], "fake_spectra", total) / _series(pick[k], setup, total),
                color=st["color"],
                marker=st["marker"],
                ls=ls,
                lw=2.2,
                ms=8,
                label=f"{st['name']}, over fake_spectra {k}",
            )
    axs[0].set_title("total", fontsize=FONT_MIN["title"])
    axs[1].set_title("speed-up over fake_spectra", fontsize=FONT_MIN["title"])
    axs[1].axhline(1.0, color=DIM, lw=1.2)
    axs[2].set_title("peak anonymous memory", fontsize=FONT_MIN["title"])
    for k, ax in enumerate(axs):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel({0: "wall time [s]", 1: "speed-up", 2: "memory [GB]"}[k])
        _legend(ax, loc="best", fontsize=FONT_MIN["legend"] - 1)
    _plain_log_ticks(axs[1])
    _plain_log_ticks(axs[2])
    time_marks(axs[0], "y")
    _row_ticks(axs, pick[b], ticks)
    add_panel_letters(list(axs))
    return fig, axs


def plot_sweep_timelines(records: dict, *, ram_GB: float = 125.0, vram_GB: float = 12.0, figsize=None):
    """Memory against time in the measured run (notebook 4), one row per setup (``records`` {setup: record}): the
    process's anonymous memory (solid) and file-backed pages (dashed), the system's available memory (dotted), the GPU's
    device memory (NVML; right axis) for the GPU, the stages shaded (``sweeps.MEMORY_STAGES``), this machine's RAM and
    VRAM dash-dotted. Returns (fig, axs)."""
    from skewerjax_fs.sweeps import memory_stage

    setups = list(records)
    fig, axs = plt.subplots(len(setups), 1, figsize=figsize or (22, 4.0 * len(setups) + 1.2), layout="constrained", squeeze=False)
    axs = axs[:, 0]
    seen = set()
    for ax, setup in zip(axs, setups):
        r = records[setup]
        tl = r["timeline"]
        t = np.asarray(tl["t"], float)
        marks = [(m[0], memory_stage(m[1])) for m in r["markers"]]
        t0 = next((m[0] for m in r["markers"] if m[1] == "setup"), t[0])
        merged = []  # consecutive markers of the same stage merged: one span each
        for tm, st in marks:
            if tm < t0 - 1e-9:
                continue
            if not merged or merged[-1][1] != st:
                merged.append((tm - t0, st))
        keep = t >= t0
        tt = t[keep] - t0
        for a, b, st in _stage_spans(merged, tt[-1]):
            if st is None:
                continue
            lab = MEMORY_STAGE_LABELS[st]
            ax.axvspan(a, b, color=MEMORY_STAGE_COLORS[st], alpha=0.25, lw=0, label=None if lab in seen else lab)
            seen.add(lab)
        an, fi, av = (np.asarray(tl[k], float)[keep] for k in ("anon_GB", "file_GB", "avail_GB"))
        ax.plot(tt, an, color=FG, lw=2.2, label=None if "anon" in seen else "process: anonymous memory")
        ax.plot(tt, fi, color=FG, lw=1.5, ls="--", label=None if "file" in seen else "process: file-backed pages")
        ax.plot(tt, av, color=DIM, lw=1.2, ls=":", label=None if "avail" in seen else "system: available memory")
        ax.axhline(
            ram_GB,
            color=PALETTE["red"],
            lw=1.4,
            ls="-.",
            label=None if "ram" in seen else f"this machine's RAM ({ram_GB:.0f} GB)",
        )
        seen |= {"anon", "file", "avail", "ram"}
        ax.set(xlim=(0, max(tt[-1], 1e-3)), ylabel="host memory [GB]", yscale="log", ylim=(0.05, ram_GB * 1.8))
        time_marks(ax, "x")
        title = f"{_setup_name(setup)}: peak {np.nanmax(an):.1f} GB anonymous, {np.nanmax(fi):.1f} GB file-backed"
        g = np.asarray(tl.get("gpu_GB") or [np.nan] * t.size, float)[keep]
        if np.any(np.isfinite(g)):
            a2 = ax.twinx()
            a2.plot(tt, g, color=PALETTE["green"], lw=2.2)
            a2.axhline(vram_GB, color=PALETTE["green"], lw=1.4, ls="-.")
            a2.set_ylim(0, vram_GB * 1.1)
            a2.set_ylabel("GPU memory [GB]", color=PALETTE["green"])
            a2.tick_params(axis="y", colors=PALETTE["green"])
            title += f"; GPU {np.nanmax(g):.2f} GB (green, right axis)"
        ax.set_title(title, loc="left", fontsize=FONT_MIN["title"])
    axs[-1].set_xlabel("time since the measured run started [s]")
    h, lab = [], []
    for ax in axs:
        hh, ll = ax.get_legend_handles_labels()
        h, lab = h + hh, lab + ll
    _legend(fig, handles=h, labels=lab, loc="outside lower center", ncols=4, fontsize=FONT_MIN["legend"])
    add_panel_letters(axs)
    return fig, axs


def plot_sweep_memory_stages(rows: list, *, figsize=None):
    """The peak memory of every setup in each stage, one row per configuration of a sweep (notebook 4): groups of bars,
    one group per stage of ``sweeps.MEMORY_STAGES`` and one for the GPU's device memory, one bar per setup (its colour),
    the process's anonymous memory on a log axis; a setup without a record says why. Returns (fig, axs (n,))."""
    from skewerjax_fs.sweeps import MEMORY_STAGES, SETUPS, stage_memory

    n = len(rows)
    fig, axs = plt.subplots(n, 1, figsize=figsize or (22, 1.2 + 2.8 * n), squeeze=False, layout="constrained", sharex=True)
    axs = axs[:, 0]
    groups = [*MEMORY_STAGES, "GPU"]
    w = 0.8 / len(SETUPS)
    for ax, row in zip(axs, rows):
        top = 0.0
        for i, setup in enumerate(SETUPS):
            st = SWEEP_SETUP_STYLES[setup]
            xs = np.arange(len(groups)) + (i - (len(SETUPS) - 1) / 2) * w
            if setup not in row["records"]:
                continue
            rec = row["records"][setup]
            sm = stage_memory(rec)
            vals = [sm.get(g, {}).get("anon_GB", np.nan) for g in MEMORY_STAGES] + [rec["peak"].get("gpu_GB") or np.nan]
            ax.bar(xs, vals, w, color=st["color"], edgecolor=BG, hatch=[None] * len(MEMORY_STAGES) + ["//"], label=st["name"])
            for xx, vv in zip(xs, vals):
                if np.isfinite(vv):
                    ax.text(xx, vv * 1.08, f"{vv:.2g}", ha="center", va="bottom", fontsize=FONT_MIN["legend"] - 3)
                    top = max(top, vv)
        miss = [
            f"{SWEEP_SETUP_STYLES[s]['name']}: {row['missing'].get(s, 'pending').replace('_', ' ')}"
            for s in SETUPS
            if s not in row["records"]
        ]
        if miss:
            _textbox(ax, 0.99, 0.92, "; ".join(miss), transform=ax.transAxes, ha="right", va="top")
        ax.set_yscale("log")
        ax.set_ylim(0.1, max(top, 1.0) * 4.0)
        ax.set_ylabel("peak [GB]")
        ax.set_title(row["label"], loc="left", fontsize=FONT_MIN["title"])
    axs[-1].set_xticks(range(len(groups)), [_MEMORY_GROUP_TICKS[g] for g in groups], fontsize=FONT_MIN["legend"])
    h, lab = axs[0].get_legend_handles_labels()
    _legend(fig, handles=h, labels=lab, loc="outside lower center", ncols=3, fontsize=FONT_MIN["legend"])
    add_panel_letters(axs)
    return fig, axs


def plot_sweep_memory_scaling(
    rows: list, *, xlabel: str, ram_GB: float = 125.0, vram_GB: float = 12.0, ticks: bool = False, figsize=(22, 13)
):
    """How the memory scales along a sweep (notebook 4): (a)-(c) one panel per setup, the peak anonymous memory in each
    stage of ``sweeps.MEMORY_STAGES``, the peak of the run (thick) and of its file-backed pages (dashed), log-log, with
    slopes; (d) the peak anonymous memory of the three setups, with the min-max over the runs along the axes, and this
    machine's RAM; (e) the GPU's device memory of the GPU
    setup, its VRAM; (f) what the codes hold that is known by its size: SkewerJAX's store, its output tau, the largest
    tile's contributions, fake_spectra's output tau. Returns (fig, axs (2, 3))."""
    from skewerjax_fs.sweeps import MEMORY_STAGES, SETUPS, stage_memory

    x = np.array([row["x"] for row in rows], dtype=float)
    fig, axs = plt.subplots(2, 3, figsize=figsize, layout="constrained", sharex=True)
    panels = list(axs.ravel())
    for ax in panels:
        _keep_corner_free(ax)
    peak = {s: _series(rows, s, lambda r: r["peak"]["anon_GB"]) for s in SETUPS}
    for ax, setup in zip(panels[:3], SETUPS):
        for k in MEMORY_STAGES:
            y = _series(rows, setup, lambda r, k=k: stage_memory(r).get(k, {}).get("anon_GB", np.nan))
            if not np.any(np.isfinite(y)):
                continue
            ax.plot(
                x,
                y,
                color=MEMORY_STAGE_COLORS[k],
                marker="o",
                ms=6,
                lw=2.0,
                label=MEMORY_STAGE_LABELS[k].split(" (")[0] + _log_slope_label(x, y),
            )
        fi = _series(rows, setup, lambda r: r["peak"]["file_GB"])
        ax.plot(x, peak[setup], color=FG, lw=3.0, marker="D", ms=7, label="peak, anonymous" + _log_slope_label(x, peak[setup]))
        ax.plot(x, fi, color=FG, lw=1.6, ls="--", marker="D", ms=5, label="peak, file-backed")
        ax.set_title(_setup_name(setup), fontsize=FONT_MIN["title"])
        ax.set_yscale("log")
        _room_below([ax], 2.0)  # the legend in the lower corner, under the curves
        _legend(ax, loc="lower right", fontsize=FONT_MIN["legend"] - 1)
    for setup in SETUPS:
        st = SWEEP_SETUP_STYLES[setup]
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=8)
        panels[3].plot(x, peak[setup], label=st["name"] + _log_slope_label(x, peak[setup]), **kw)
        _spread_bars(panels[3], x, rows, setup, "anon_GB")
    panels[3].axhline(ram_GB, color=PALETTE["red"], lw=1.4, ls="-.", label=f"this machine's RAM ({ram_GB:.0f} GB)")
    panels[3].set_title("peak anonymous memory", fontsize=FONT_MIN["title"])
    g = _series(rows, "skewerjax_gpu", lambda r: r["peak"].get("gpu_GB") or np.nan)
    st = SWEEP_SETUP_STYLES["skewerjax_gpu"]
    panels[4].plot(
        x,
        g,
        color=st["color"],
        marker=st["marker"],
        ls=st["ls"],
        lw=st["lw"],
        ms=8,
        label="SkewerJAX, GPU: peak" + _log_slope_label(x, g),
    )
    g0 = _series(rows, "skewerjax_gpu", lambda r: (r.get("baseline") or {}).get("gpu_GB", np.nan))
    panels[4].plot(x, g0, color=st["color"], ls=":", lw=1.6, label="at the start of the run (CUDA context, kernels)")
    panels[4].axhline(vram_GB, color=PALETTE["green"], lw=1.4, ls="-.", label=f"this machine's VRAM ({vram_GB:.0f} GB)")
    panels[4].set_title("GPU device memory (NVML)", fontsize=FONT_MIN["title"])
    known = [
        ("SkewerJAX: the store", "skewerjax_cpu", lambda r: r["skewerjax"]["store_bytes"] / 1e9, PALETTE["blue"], "-"),
        (
            r"SkewerJAX: the output $\tau$ (float32)",
            "skewerjax_cpu",
            lambda r: r["skewerjax"]["tau_bytes"] / 1e9,
            PALETTE["blue"],
            "--",
        ),
        (
            "SkewerJAX: the largest tile's contributions",
            "skewerjax_cpu",
            lambda r: r["tiles"]["total"]["max_contributions_bytes"] / 1e9,
            PALETTE["blue"],
            ":",
        ),
        (
            r"fake_spectra: the output $\tau$ (float64)",
            "fake_spectra",
            lambda r: r["fake_spectra"]["tau_bytes"] / 1e9,
            PALETTE["grey"],
            "--",
        ),
    ]
    for lab, setup, f, col, ls in known:
        y = _series(rows, setup, f)
        panels[5].plot(x, y, color=col, ls=ls, lw=2.2, marker="o", ms=6, label=lab + _log_slope_label(x, y))
    panels[5].set_title("what the codes hold, by its size", fontsize=FONT_MIN["title"])
    panels[5].set_yscale("log")
    v = np.concatenate([np.asarray(ln.get_ydata(), float) for ln in panels[5].get_lines()])
    v = v[np.isfinite(v) & (v > 0)]
    span = float(np.log10(v.max() / v.min())) if v.size else 0.0
    _room_below([panels[5]], max(1.5, 0.45 * span))  # its wide legend (~ a quarter of the panel) below every curve
    for ax in panels[3:]:
        _legend(ax, loc="lower right" if ax is panels[5] else "best", fontsize=FONT_MIN["legend"] - 1)
    for k, ax in enumerate(panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel if k >= 3 else "")
        ax.set_ylabel("memory [GB]")
    _row_ticks(panels, rows, ticks)
    add_panel_letters(panels)
    return fig, axs


def plot_dag(highlight=(), **kw):
    """The dependency graph of SkewerJAX-core's ingredients with fake_spectra, the external reference (``dag.FS_DAG``;
    ``external=True`` draws it): ``skewerjax.utils.plotting.plot_dag`` with that specification."""
    from skewerjax.utils.plotting import plot_dag as _plot_dag

    from skewerjax_fs.dag import FS_DAG

    return _plot_dag(highlight, spec=kw.pop("spec", FS_DAG), **kw)
