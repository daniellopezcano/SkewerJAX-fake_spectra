"""The tables of notebooks 4 and 5, as Markdown, from the rows of ``campaign.rows`` (one per configuration, every setup
the mean of its runs along the axes, ``sweeps.aggregate``) or from the records themselves.

* time (notebook 5): ``totals_table``, ``axes_table`` (sweep A: the three axes of every configuration),
  ``host_device_table``, ``threads_table`` (the CPU sets), ``time_model_table``
  (what the time of SkewerJAX's stages follows: contributions, pixels, bytes read);
* memory (notebook 4): ``peaks_table``, ``memory_model_table`` (what the memory is made of: the store per cell, the
  output, the rest);
* the measurements: ``monitor_table`` (what the launcher's monitor saw around the runs of a sweep);
* two versions of fake_spectra (``versions.FS_VERSIONS``): ``fs_versions_table``, its time, memory and reads and
  SkewerJAX's speed-ups with each, configuration by configuration.
"""

from __future__ import annotations

import numpy as np

from skewerjax_fs import sweeps as W


def pm(rec: dict, key: str, value: float, fmt: str = ",.1f") -> str:
    """A mean with +- half the range of its runs along the axes (``aggregate``'s ``spread[key]``), and the number of runs
    when not 3; a single run (sweeps B, C and D: along y only) is the value alone."""
    lo, hi = rec["spread"][key]
    if rec.get("n_runs", 1) == 1:
        return f"{value:{fmt}}"
    return f"{value:{fmt}} ± {(hi - lo) / 2:{fmt}}" + ("" if rec["n_runs"] == 3 else f" [{rec['n_runs']} runs]")


def _flag(row: dict, s: str) -> str:
    return " ⚑" if row.get("flagged", {}).get(s) else ""


def _total(rec: dict) -> float:
    return float(sum(rec["stages"].values()))


def totals_table(rows: list, per: str) -> str:
    """The total of every setup (mean over the axes ± half their range; SkewerJAX's compilation inside it in brackets),
    the speed-ups (of the means) and the bytes each code read. ⚑: a run of the mean was flagged by the monitor."""
    out = [
        f"| {per} | fake_spectra [s] | SkewerJAX CPU [s] (compiling) | SkewerJAX GPU [s] (compiling) | speed-up CPU | speed-up GPU | read: fake_spectra / SkewerJAX [GB] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rec = row["records"]
        tot = {s: _total(rec[s]) for s in rec}

        def cell(s):
            if s not in tot:
                return row["missing"].get(s, "").replace("_", " ")
            c = W.compile_seconds(rec[s])
            return pm(rec[s], "wall", tot[s]) + (f" ({c:.0f})" if c else "") + _flag(row, s)

        sp = lambda s: f"{tot['fake_spectra'] / tot[s]:.2f}x" if s in tot and "fake_spectra" in tot else ""  # noqa: E731
        rd = " / ".join(f"{rec[s]['read_GB']:.0f}" if s in rec else "-" for s in ("fake_spectra", "skewerjax_cpu"))
        out.append(
            f"| {row['label']} | {cell('fake_spectra')} | {cell('skewerjax_cpu')} | {cell('skewerjax_gpu')} | {sp('skewerjax_cpu')} | {sp('skewerjax_gpu')} | {rd} |"
        )
    return "\n".join(out)


def axes_table(rows: list, per: str) -> str:
    """The total of every run along y, x and z and their spread, (max - min) / mean, per configuration and setup (sweep A,
    the only one run along the three axes). A spread of a few per cent says that one axis measures a configuration: why
    sweeps B, C and D run along y only."""
    out = [f"| {per} | " + " | ".join(f"{W.SETUP_NAMES[s]}: y / x / z [s] (spread)" for s in W.SETUPS) + " |"]
    out.append("|---|" + "---:|" * len(W.SETUPS))
    worst = {}
    for row in rows:
        cells = []
        for s in W.SETUPS:
            runs = (row["records"].get(s) or {}).get("runs") or {}
            t = {ax: _total(r) for ax, r in runs.items()}
            if not t:
                cells.append(row["missing"].get(s, "").replace("_", " "))
                continue
            vals = " / ".join(f"{t[ax]:,.0f}" if ax in t else "-" for ax in "yxz")
            sp = (max(t.values()) - min(t.values())) / float(np.mean(list(t.values()))) if len(t) > 1 else float("nan")
            if len(t) > 1:
                worst[s] = max(worst.get(s, 0.0), sp)
            cells.append(f"{vals} ({100 * sp:.1f} %)" if np.isfinite(sp) else vals)
        out.append(f"| {row['label']} | " + " | ".join(cells) + " |")
    if worst:
        out.append("")
        out.append("Largest spread: " + "; ".join(f"{W.SETUP_NAMES[s]} {100 * v:.1f} %" for s, v in worst.items()) + ".")
    return "\n".join(out)


HOST = ("io", "selection", "physics", "store")  # the host stages that the two SkewerJAX setups share


def host_device_table(rows: list, per: str) -> str:
    """SkewerJAX on the CPU against the GPU (CPU / GPU in every cell): the host stages (wall and CPU time), the device's
    tau sum, the host's crossings and contributions not hidden behind it."""
    out = [
        "SkewerJAX, CPU / SkewerJAX, GPU:\n",
        f"| {per} | host stages, wall [s] | host stages, CPU time [core-s] | $\\tau$ sum (device) [s] | crossings and contributions, exposed [s] |",
        "|---|---:|---:|---:|---:|",
    ]
    pair = lambda f, rec: " / ".join(f"{f(rec[s]):,.1f}" if s in rec else "-" for s in ("skewerjax_cpu", "skewerjax_gpu"))  # noqa: E731
    for row in rows:
        rec = row["records"]
        out.append(
            f"| {row['label']} | {pair(lambda r: sum(r['stages'][k] for k in HOST), rec)} | "
            f"{pair(lambda r: sum(W.cpu_stages(r)[k] for k in HOST), rec)} | {pair(lambda r: r['stages']['engine'], rec)} | "
            f"{pair(lambda r: r['stages']['crossings'], rec)} |"
        )
    return "\n".join(out)


def _monitor_mean(rec: dict, key: str):
    vals = [((r.get("environment") or {}).get("monitor") or {}).get(key) for r in rec.get("runs", {}).values()]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def threads_table(rows: list) -> str:
    """Sweep D: per CPU set and setup, the total (± half the range over the axes), the speed-up over the setup's own
    smallest set, the parallel efficiency per thread and per physical core, the cores busy on average and the mean clock
    of the set's CPUs during the runs (the monitor's)."""
    from skewerjax_fs.campaign import CPU_SETS

    if not rows:
        return ""
    first = {s: _total(rows[0]["records"][s]) for s in rows[0]["records"]}
    th0, co0 = CPU_SETS[rows[0]["cpus"]]["threads"], CPU_SETS[rows[0]["cpus"]]["cores"]
    out = [
        f"| CPU set | threads / cores | setup | total [s] | speed-up over {rows[0]['cpus']} | efficiency per thread | per core | cores busy | clock [GHz] |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cs = CPU_SETS[row["cpus"]]
        for s in W.SETUPS:
            if s not in row["records"]:
                out.append(
                    f"| {row['cpus']} | {cs['threads']} / {cs['cores']} | {W.SETUP_NAMES[s]} | {row['missing'].get(s, '')} | | | | | |"
                )
                continue
            r = row["records"][s]
            t = _total(r)
            sp = first[s] / t if s in first else float("nan")
            eff_t = sp / (cs["threads"] / th0)
            eff_c = sp / (cs["cores"] / co0)
            busy = r["cpu_s"] / t if t > 0 else float("nan")
            f = _monitor_mean(r, "freq_MHz_mean")
            out.append(
                f"| {row['cpus']} | {cs['threads']} / {cs['cores']} | {W.SETUP_NAMES[s]}{_flag(row, s)} | {pm(r, 'wall', t)} | {sp:.2f}x | "
                f"{eff_t:.0%} | {eff_c:.0%} | {busy:.1f} | {'' if f is None else f'{f / 1000:.2f}'} |"
            )
    return "\n".join(out)


def time_model_table(rows: list) -> str:
    """What SkewerJAX's time follows, per configuration and setup: skewers, pixels per skewer, contributions per line
    (millions), the tau sum and its time per million contributions, the pass and the bytes it read (and their rate), the
    cells kept. The inputs of a time model (counts x per-unit costs)."""
    out = [
        "| configuration | setup | skewers | pixels | contributions per line [M] | $\\tau$ sum [s] | s per M contributions | pass [s] | read [GB] | GB/s | cells kept [M] |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        for s in ("skewerjax_cpu", "skewerjax_gpu"):
            if s not in row["records"]:
                continue
            r = row["records"][s]
            sj, tl = r.get("skewerjax", {}), r["tiles"]["total"]
            per_line = tl.get("n_contributions_per_line") or []
            n_c = tl.get("n_contributions") or sum(per_line) or float("nan")
            tau = r["stages"]["engine"]
            p = r["pass"].get("pass_s", float("nan")) + r["stages"].get("store", 0.0)
            rd = r.get("read_GB", float("nan"))
            io = r["stages"].get("io", float("nan"))
            out.append(
                f"| {row['label']} | {W.SETUP_NAMES[s]} | {row['n'] ** 2:,} | {sj.get('nbins', '')} | "
                + (" + ".join(f"{x / 1e6:,.1f}" for x in per_line) if per_line else f"{n_c / 1e6:,.1f}")
                + f" | {tau:,.1f} | {tau / (n_c / 1e6):.3f} | {p:,.1f} | {rd:,.1f} | {rd / io if io and io > 0 else float('nan'):.2f} | {r['pass'].get('n_needed', 0) / 1e6:,.1f} |"
            )
    return "\n".join(out)


def peaks_table(rows: list) -> str:
    """The peak of every setup: anonymous (mean over the axes ± half their range) / file-backed host memory, the GPU's
    device memory, SkewerJAX's store, and the stage of SkewerJAX CPU's peak."""
    out = [
        "anonymous (mean over the axes ± half their range) / file-backed host memory, and the GPU's device memory in brackets:\n",
        "| configuration | fake_spectra [GB] | SkewerJAX CPU [GB] | SkewerJAX GPU [GB] (GPU) | SkewerJAX's store [GB] | stage of SkewerJAX CPU's peak |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        rec = row["records"]
        cell = lambda s: (  # noqa: E731
            pm(rec[s], "anon_GB", rec[s]["peak"]["anon_GB"], ".1f")
            + f" / {rec[s]['peak']['file_GB']:.1f}"
            + (f" ({rec[s]['peak']['gpu_GB']:.2f})" if s == "skewerjax_gpu" and rec[s]["peak"].get("gpu_GB") is not None else "")
            + _flag(row, s)
            if s in rec
            else row["missing"].get(s, "").replace("_", " ")
        )
        store = f"{rec['skewerjax_cpu']['skewerjax']['store_bytes'] / 1e9:.1f}" if "skewerjax_cpu" in rec else ""
        where = ""
        if "skewerjax_cpu" in rec:
            sm = W.stage_memory(rec["skewerjax_cpu"])
            where = max(sm, key=lambda k: np.nan_to_num(sm[k]["anon_GB"]))
        out.append(
            f"| {row['label']} | {cell('fake_spectra')} | {cell('skewerjax_cpu')} | {cell('skewerjax_gpu')} | {store} | {where} |"
        )
    return "\n".join(out)


def memory_model_table(rows: list) -> str:
    """What SkewerJAX's memory is made of, per configuration (the CPU setup): the cells kept and their share of the
    snapshot, the store and its bytes per kept cell, the output tau, the largest tile's contributions, the peak and what
    is left of it beyond the store and the output (the pass's blocks, the tiles in preparation, the runtime). The inputs
    of a memory model (counts x bytes per unit)."""
    out = [
        "| configuration | cells kept [M] (share) | store [GB] | bytes per kept cell | output $\\tau$ [GB] | largest tile's contributions [GB] | peak [GB] | peak − store − output [GB] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        r = row["records"].get("skewerjax_cpu")
        if r is None:
            continue
        sj, p = r.get("skewerjax", {}), r["pass"]
        kept = p.get("n_needed", 0)
        store, tau = sj.get("store_bytes", 0) / 1e9, sj.get("tau_bytes", 0) / 1e9
        peak = r["peak"]["anon_GB"]
        out.append(
            f"| {row['label']} | {kept / 1e6:,.1f} ({p.get('fraction', float('nan')):.0%}) | {store:,.1f} | "
            f"{sj.get('store_bytes', 0) / max(kept, 1):.1f} | {tau:,.2f} | {r['tiles']['total']['max_contributions_bytes'] / 1e9:.2f} | "
            f"{peak:,.1f} | {peak - store - tau:,.1f} |"
        )
    return "\n".join(out)


def monitor_table(rows: list) -> str:
    """What the launcher's monitor saw around the runs of a sweep, per configuration and setup (means over the axes):
    the run's own cores, the other processes' cores (mean, max), the kernel's cores (I/O on the run's behalf), the
    lowest available memory, the mean clock and the highest temperature; ⚑ when a run was flagged."""
    out = [
        "| configuration | setup | run [cores] | others [cores] mean / max | kernel [cores] | min. available [GB] | clock [GHz] | max. temp. [°C] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    f = lambda x, fmt: "" if x is None else f"{x:{fmt}}"  # noqa: E731
    for row in rows:
        for s in W.SETUPS:
            r = row["records"].get(s)
            if r is None:
                continue
            m = lambda k: _monitor_mean(r, k)  # noqa: E731
            fr = m("freq_MHz_mean")
            out.append(
                f"| {row['label']} | {W.SETUP_NAMES[s]}{_flag(row, s)} | {f(m('run_cores_mean'), '.1f')} | {f(m('others_cores_mean'), '.2f')} / {f(m('others_cores_max'), '.1f')} | "
                f"{f(m('kernel_cores_mean'), '.2f')} | {f(m('min_avail_GB'), '.0f')} | {'' if fr is None else f'{fr / 1000:.2f}'} | {f(m('temp_C_max'), '.0f')} |"
            )
    return "\n".join(out)


def fs_versions_table(rows_ref: list, rows_new: list, per: str, names=("ref", "new")) -> str:
    """fake_spectra measured with two of its versions on the same configurations (``campaign.rows`` of
    ``campaign.load_campaign(version)`` for each; the SkewerJAX setups are the same records in both): per configuration,
    fake_spectra's total, peak anonymous memory and bytes read with each version and the change, and SkewerJAX's
    speed-ups over each (CPU and GPU). ``names``: the two versions' labels. A configuration missing from either is
    shown with what is there."""
    a, b = names
    out = [
        f"| {per} | fake_spectra {a} [s] | {b} [s] | change | peak {a} [GB] | {b} [GB] | change | read {a} / {b} [GB] "
        f"| speed-up CPU {a} → {b} | speed-up GPU {a} → {b} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ref = {row["label"]: row for row in rows_ref}
    for row in rows_new:
        old = ref.get(row["label"], {"records": {}, "missing": {}})
        fa, fb = old["records"].get("fake_spectra"), row["records"].get("fake_spectra")
        ta, tb = (_total(r) if r else None for r in (fa, fb))
        ma, mb = (r["peak"]["anon_GB"] if r else None for r in (fa, fb))
        num = lambda x, f: "-" if x is None else f"{x:{f}}"  # noqa: E731
        chg = lambda x, y: "" if x is None or y is None else f"{(y - x) / x:+.1%}"  # noqa: E731

        def sp(s, fs_rec, t_fs):
            sj = row["records"].get(s)
            return "-" if sj is None or fs_rec is None else f"{t_fs / _total(sj):.2f}x"

        rd = " / ".join("-" if r is None else f"{r['read_GB']:.0f}" for r in (fa, fb))
        out.append(
            f"| {row['label']} | {num(ta, ',.1f')} | {num(tb, ',.1f')}{_flag(row, 'fake_spectra')} | {chg(ta, tb)} "
            f"| {num(ma, '.2f')} | {num(mb, '.2f')} | {chg(ma, mb)} | {rd} "
            f"| {sp('skewerjax_cpu', fa, ta)} → {sp('skewerjax_cpu', fb, tb)} | {sp('skewerjax_gpu', fa, ta)} → {sp('skewerjax_gpu', fb, tb)} |"
        )
    return "\n".join(out)
