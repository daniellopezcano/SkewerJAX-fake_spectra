"""The scaling campaign of notebooks 4 and 5 (the second one, 2026-12): which runs make it, on which CPUs, in what
order, and how the notebooks read its records. ``scripts/run_scaling.py`` launches it; ``sweeps`` is the worker.

**What is compared.** fake_spectra, every option at its default, its sightlines handed over shuffled (``sweeps``: its
static OpenMP schedule would otherwise leave most of its threads idle on TNG's outer-fuzz files); SkewerJAX's default
stream mode with fake_spectra's single-epoch box conventions, on the CPU and on the GPU. Every configuration runs for
line set of its sweep (``sweeps.LINE_SETS``: Lyα alone, and Lyα with Si III 1206) along the axes of its sweep. Sweep A
runs every configuration along x, y and z (three runs of the same amount of work: the notebooks show their mean and
spread, and the spread says whether one axis is enough); B, C and D run along y only, as the first campaign showed and
sweep A checks again (SkewerJAX's three axes within 3 %, fake_spectra's too once its sightlines are shuffled).

**The four sweeps** (``SWEEPS``), each varying one thing:

* **A, skewers**: TNG50-2, n = 32 ... 512 skewers per side, every CPU, both line sets, x, y and z;
* **B, resolution**: TNG50-4, TNG50-3, TNG50-2 (19 M, 152 M, 1.2 G cells in the same 35 Mpc/h box) at 512^2, both line
  sets, y;
* **C, box**: TNG50-3, TNG100-3, TNG300-3 (35, 75, 205 Mpc/h; 1,320, 2,829 and 7,734 pixels of 3 km/s per skewer) at
  512^2. The boxes differ in resolution too (cells of 66, 166 and 329 ckpc/h), so the sweep measures how the costs
  follow the box and the pixels of a skewer at about the same number of cells crossed (N^(1/3) = 534, 452, 623); both
  line sets, y;
* **D, CPUs**: TNG50-2 at 512^2 on the CPU sets of ``CPU_SETS`` (4 and 8 performance cores, the 8 with their
  hyperthreads, every physical core, every logical CPU), Lyα alone (sweep A gives the second line's cost), y.

A configuration that belongs to several sweeps (TNG50-2 at 512^2 on every CPU: A, B and D; TNG50-3 at 512^2: B and C)
is run once. ``plan`` lists the runs in order (A by n ascending, then B, C, D, the slowest CPU sets last); ``SAVE_TAU``
says which runs keep their spectra (TNG50-2, 512^2, SkewerJAX on the GPU, Lyα + Si III, every CPU, the three axes of
sweep A: 8.3 GB in ``SKEWERS``).

**The CPU sets** (``cpu_topology``, ``cpu_set``) come from this machine's topology (``/sys``): the i9-13900KF has 8
performance cores (P), each with two hardware threads (hyperthreads: logical CPUs 0-15, two per core), and 16
efficiency cores (E: logical CPUs 16-31, one thread each, a lower clock). A hyperthread is not a core: the two threads
of a P-core share its execution units. So the sets are defined by cores, one thread per core except where the
hyperthreads are the point (``CPU_SETS``). A set needs a hybrid CPU of this kind; "all" works anywhere.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
from pathlib import Path

import numpy as np

from skewerjax_fs import sweeps as W

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "scaling_v2"  # SkewerJAX's records of this campaign (fake_spectra's: ``fs_results``)
LOGS = REPO / "logs" / "scaling_v2"  # the launcher's logs (git-ignored)
SKEWERS = REPO / "results" / "skewers"  # the spectra kept (SAVE_TAU; git-ignored)


def fs_results(version: str | None = None) -> Path:
    """The records of fake_spectra's runs of this campaign for ``version`` (default ``versions.FS_VERSION``):
    ``results/fs_<commit>/scaling_v2/``. Each version of fake_spectra has its own; SkewerJAX's are in ``RESULTS``."""
    from skewerjax_fs.versions import fs_folder

    return fs_folder("results", version) / "scaling_v2"


class RecordDirs:
    """Where the launcher reads and writes the records of a run: ``dirs / "<id>.json"`` is in ``fake_spectra`` for a
    fake_spectra run (``<id>`` ends in ``_fake_spectra``), in ``skewerjax`` for the others."""

    def __init__(self, skewerjax, fake_spectra):
        self.skewerjax, self.fake_spectra = Path(skewerjax), Path(fake_spectra)

    def __truediv__(self, name: str) -> Path:
        return (self.fake_spectra if Path(name).stem.endswith("_fake_spectra") else self.skewerjax) / name

    def mkdir(self, **kw):
        self.skewerjax.mkdir(**kw)
        self.fake_spectra.mkdir(**kw)

    def __str__(self) -> str:
        return f"{self.skewerjax} (SkewerJAX) and {self.fake_spectra} (fake_spectra)"


def load_campaign(fs_version: str | None = None, skewerjax=RESULTS) -> dict:
    """{id: record} of the campaign with the fake_spectra of ``fs_version`` (default ``versions.FS_VERSION``): SkewerJAX's
    records from ``skewerjax`` and fake_spectra's from ``fs_results(fs_version)`` (``sweeps.load_records``; a record of
    the other setup in either folder is left out)."""
    sj = {k: r for k, r in W.load_records(skewerjax).items() if r.get("config", {}).get("setup") != "fake_spectra"}
    folder = fs_results(fs_version)
    fs = W.load_records(folder) if folder.is_dir() else {}
    fs = {k: r for k, r in fs.items() if r.get("config", {}).get("setup") == "fake_spectra"}
    return {**sj, **fs}


V1_TIMES = Path(__file__).with_name("v1_times.json")  # the first campaign's wall times (2026-11; its records are in git
# history, results/scaling/ at commit a2fd60c), for the estimates of ``estimate_s``

AXES = ("y", "x", "z")  # the order of the runs of a configuration (a sweep's ``axes`` keep this order)
LINE_SETS = tuple(W.LINE_SETS)  # ("lya", "lya_si3")
SWEEPS = {
    "A": dict(
        name="skewers",
        title="the number of skewers",
        sims=("TNG50-2",),
        sides=(32, 64, 128, 256, 512),
        cpus=("all",),
        axes=AXES,
        lines=LINE_SETS,
        varies="the skewers: n = 32, 64, 128, 256, 512 per side (1,024 to 262,144 skewers)",
        fixed="TNG50-2; every logical CPU (32 threads)",
    ),
    "B": dict(
        name="resolution",
        title="the resolution (cells in the same box)",
        sims=("TNG50-4", "TNG50-3", "TNG50-2"),
        sides=(512,),
        cpus=("all",),
        axes=("y",),
        lines=LINE_SETS,
        varies="the gas cells in the same 35 Mpc/h box: 19 M, 152 M, 1.2 G (TNG50-4, -3, -2)",
        fixed="512^2 skewers; every logical CPU; skewers along y",
    ),
    "C": dict(
        name="box",
        title="the box size",
        sims=("TNG50-3", "TNG100-3", "TNG300-3"),
        sides=(512,),
        cpus=("all",),
        axes=("y",),
        lines=LINE_SETS,
        varies="the box: 35, 75, 205 Mpc/h (TNG50-3, TNG100-3, TNG300-3): 1,320, 2,829, 7,734 pixels per skewer",
        fixed="512^2 skewers; every logical CPU; skewers along y; about the same cells crossed per skewer",
    ),
    "D": dict(
        name="cpus",
        title="the CPUs",
        sims=("TNG50-2",),
        sides=(512,),
        cpus=("all", "P8E16", "P8HT", "P8", "P4"),
        axes=("y",),
        lines=("lya",),
        varies="the CPU set: 4 and 8 P-cores, 8 P-cores with hyperthreads, every physical core, every logical CPU",
        fixed="TNG50-2, 512^2 skewers; Lyα alone; skewers along y",
    ),
}
SWEEP_ORDER = ("A", "B", "C", "D")
SAVE_TAU = dict(sim="TNG50-2", n=512, setup="skewerjax_gpu", cpus="all", lines="lya_si3")
"""The runs whose spectra are kept (every key must match; the three axes)."""
FS_ORDER = "shuffled"  # the order fake_spectra receives the sightlines in (sweeps.ORDERS)

CPU_SETS = {
    "P4": dict(threads=4, cores=4, text="4 performance cores, one thread each"),
    "P8": dict(threads=8, cores=8, text="the 8 performance cores, one thread each"),
    "P8HT": dict(threads=16, cores=8, text="the 8 performance cores with both hyperthreads (16 threads)"),
    "P8E16": dict(threads=24, cores=24, text="every physical core, one thread each: 8 performance + 16 efficiency"),
    "all": dict(threads=32, cores=24, text="every logical CPU: 8 performance cores x 2 hyperthreads + 16 efficiency cores"),
}
"""The CPU sets of sweep D (``cpu_set`` gives their logical CPUs on this machine): threads, physical cores, what it is."""


# --------------------------------------------------------------------------- the CPUs of this machine
def _parse_list(s: str) -> list:
    out = []
    for part in s.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _read(path) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_topology() -> dict:
    """This machine's CPUs (``/sys``): dict(online [cpu], cores [[the logical CPUs of each physical core]],
    p_cores, e_cores (the cores of each kind; empty when the CPU is not hybrid), hybrid, max_MHz {cpu: MHz})."""
    online = _parse_list(_read("/sys/devices/system/cpu/online") or "0")
    groups = {}
    for c in online:
        sib = _read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        key = tuple(_parse_list(sib)) if sib else (c,)
        groups[key] = sorted(key)
    cores = sorted(groups.values())
    p = _read("/sys/devices/cpu_core/cpus")
    e = _read("/sys/devices/cpu_atom/cpus")
    pset, eset = set(_parse_list(p)) if p else set(), set(_parse_list(e)) if e else set()
    mhz = {}
    for c in online:
        f = _read(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")
        if f:
            mhz[c] = int(f) / 1000
    return dict(
        online=online,
        cores=cores,
        p_cores=[g for g in cores if g[0] in pset],
        e_cores=[g for g in cores if g[0] in eset],
        hybrid=bool(pset and eset),
        max_MHz=mhz,
    )


def cpu_set(name: str, topo: dict | None = None) -> list:
    """The logical CPUs of the CPU set ``name`` (``CPU_SETS``) on this machine. P4 and P8: the first thread of the
    first 4 / 8 performance cores; P8HT: both threads of the 8; P8E16: the first thread of every physical core; all:
    every logical CPU. ValueError when the machine has no such cores."""
    topo = topo or cpu_topology()
    if name == "all":
        return list(topo["online"])
    if name not in CPU_SETS:
        raise ValueError(f"unknown CPU set {name!r} (one of {tuple(CPU_SETS)}).")
    if not topo["hybrid"] or len(topo["p_cores"]) < 8:
        raise ValueError(
            f"the CPU set {name!r} needs 8 performance cores of a hybrid CPU; this machine: {len(topo['p_cores'])} P, {len(topo['e_cores'])} E."
        )
    P, E = topo["p_cores"], topo["e_cores"]
    if name == "P4":
        return [g[0] for g in P[:4]]
    if name == "P8":
        return [g[0] for g in P[:8]]
    if name == "P8HT":
        return sorted(c for g in P[:8] for c in g)
    if name == "P8E16":
        return sorted([g[0] for g in P[:8]] + [g[0] for g in E])
    raise ValueError(name)


def cpu_sets_table(topo: dict | None = None) -> str:
    """A Markdown table of the CPU sets on this machine (for the notebooks and ``run_scaling.py check``)."""
    topo = topo or cpu_topology()
    rows = ["| set | threads | physical cores | logical CPUs | what it is |", "|---|---:|---:|---|---|"]
    for k, v in CPU_SETS.items():
        try:
            cs = cpu_set(k, topo)
            txt = _ranges(cs)
        except ValueError as e:
            txt = f"not on this machine ({e})"
        rows.append(f"| {k} | {v['threads']} | {v['cores']} | {txt} | {v['text']} |")
    return "\n".join(rows)


def _ranges(cs) -> str:
    cs = sorted(cs)
    if not cs:
        return ""
    out, a, b = [], cs[0], cs[0]
    step = cs[1] - cs[0] if len(cs) > 1 else 1
    if step == 2 and all(y - x == 2 for x, y in zip(cs, cs[1:])):
        return f"{cs[0]}, {cs[1]}, ..., {cs[-1]}"
    for c in cs[1:]:
        if c == b + 1:
            b = c
            continue
        out.append(f"{a}-{b}" if b > a else f"{a}")
        a = b = c
    out.append(f"{a}-{b}" if b > a else f"{a}")
    return ", ".join(out)


# --------------------------------------------------------------------------- the plan
def _saves(sim, n, setup, cpus, lines) -> bool:
    return dict(sim=sim, n=n, setup=setup, cpus=cpus, lines=lines) == SAVE_TAU


def plan(
    sweeps=SWEEP_ORDER,
    *,
    sims=None,
    sides=None,
    axes=None,
    lines=None,
    cpus=None,
    setups=None,
    ids=None,
    save_dir=None,
    topo=None,
) -> list:
    """The runs of the campaign in order (``sweeps.run_config`` dicts, one per run, each run once with every sweep it
    belongs to in ``sweeps``), restricted by the optional filters (lists; ``ids``: shell patterns of the run ids).
    ``save_dir``: where the runs of ``SAVE_TAU`` write their spectra (default ``SKEWERS``)."""
    topo = topo or cpu_topology()
    save_dir = str(save_dir or SKEWERS)
    out, order = {}, []
    for sw in sweeps:
        S = SWEEPS[sw]
        for cp in S["cpus"]:
            try:
                cl = cpu_set(cp, topo)
            except ValueError:
                cl = None
            for n in S["sides"]:
                for sim in S["sims"]:
                    for ln in S["lines"]:
                        for ax in S["axes"]:
                            for setup in W.SETUPS:
                                c = W.run_config(
                                    sim,
                                    n,
                                    setup,
                                    ax,
                                    lines=ln,
                                    cpus=cp,
                                    cpu_list=cl,
                                    order=FS_ORDER,
                                    save_tau=_saves(sim, n, setup, cp, ln),
                                    save_dir=save_dir,
                                    sweeps=[sw],
                                )
                                if c["id"] in out:
                                    out[c["id"]]["sweeps"] = sorted(set(out[c["id"]]["sweeps"]) | {sw})
                                else:
                                    out[c["id"]] = c
                                    order.append(c["id"])
    keep = lambda c: (
        (sims is None or c["sim"] in sims)
        and (sides is None or c["n"] in sides)
        and (axes is None or c["axis"] in axes)
        and (lines is None or c["lines"] in lines)
        and (cpus is None or c["cpus"] in cpus)
        and (setups is None or c["setup"] in setups)
        and (ids is None or any(fnmatch.fnmatch(c["id"], p) for p in ids))
    )
    return [out[i] for i in order if keep(out[i])]


# --------------------------------------------------------------------------- rough estimates (progress and ETA only)
_V1 = None
CPU_FACTOR = {"all": 1.0, "P8E16": 1.3, "P8HT": 1.8, "P8": 2.3, "P4": 4.2}
LINE_FACTOR = {"lya": 0.6, "lya_si3": 1.0}
SIM_PROXY = {"TNG100-3": ("TNG50-3", 1.5), "TNG300-3": ("TNG50-3", 3.0)}


def _v1():
    global _V1
    if _V1 is None:
        _V1 = {}
        try:
            d = json.loads(V1_TIMES.read_text())["wall_s"]
        except (OSError, json.JSONDecodeError, KeyError):
            d = {}
        for k, t in d.items():
            sim, n, setup, ax = k.split("|")
            _V1[(sim, int(n), setup, ax)] = float(t)
    return _V1


def estimate_s(c: dict) -> float | None:
    """A rough wall time [s] of the run ``c`` for the launcher's progress and ETA, from the first campaign's records
    (``V1_TIMES``: Lyα + Si III, every CPU): its configuration's time (fake_spectra: its run along x, where its threads were busy, as
    the shuffled sightlines keep them), times ``LINE_FACTOR``, ``CPU_FACTOR`` and, for the boxes it did not run,
    ``SIM_PROXY``; plus 30 s of process start. None without a reference."""
    v1 = _v1()
    sim, k = c["sim"], 1.0
    if sim in SIM_PROXY:
        sim, k = SIM_PROXY[sim]
    ax = "x" if c["setup"] == "fake_spectra" else c["axis"]
    t = v1.get((sim, c["n"], c["setup"], ax))
    if t is None:
        return None
    return 30.0 + t * k * LINE_FACTOR.get(c["lines"], 1.0) * CPU_FACTOR.get(c["cpus"], 1.0)


# --------------------------------------------------------------------------- the notebooks: rows of a sweep
def _x_label(sweep: str, sim: str, n: int, cpus: str, rec: dict | None) -> tuple:
    snap = (rec or {}).get("snapshot") or {}
    if sweep == "A":
        return n * n, f"{n} x {n} = {n * n:,} skewers", f"{n}²"
    if sweep == "B":
        ng = snap.get("n_gas")
        return ng, (f"{sim}: {ng:,} cells" if ng else sim), sim
    if sweep == "C":
        L = snap.get("box_cMpc")
        nb = ((rec or {}).get("skewerjax") or (rec or {}).get("fake_spectra") or {}).get("nbins")
        lab = f"{sim}: box {L:.0f} cMpc, {snap.get('n_gas', 0):,} cells, {nb:,} pixels" if L and nb else sim
        return L, lab, sim
    if sweep == "D":
        v = CPU_SETS[cpus]
        return v["threads"], f"{cpus}: {v['threads']} threads on {v['cores']} cores ({v['text']})", cpus
    raise ValueError(sweep)


def rows(records: dict, sweep: str, lines: str = "lya_si3", *, include_flagged: bool = True) -> list:
    """The configurations of a sweep for one line set, in the order of its parameter, as the figures take them:
    [dict(x, label, tick, sim, n, cpus, lines, records {setup: the mean of its runs along the sweep's axes with status ok
    (``sweeps.aggregate``)}, missing {setup: status, when no run is ok}, failed {setup: {axis: status}}, flagged {setup:
    [axes]})]. ``include_flagged`` False leaves out the runs the monitor flagged. A configuration with no record at all
    is left out."""
    S = SWEEPS[sweep]
    keys = [(sim, n, cp) for cp in S["cpus"] for n in S["sides"] for sim in S["sims"]]
    out = []
    for sim, n, cp in keys:
        recs, miss, failed, flagged = {}, {}, {}, {}
        for s in W.SETUPS:
            got = {ax: records[i] for ax in S["axes"] if (i := W.run_id(sim, n, s, ax, lines, cp)) in records}
            ok = [r for r in got.values() if r.get("status") == "ok"]
            fl = [r["config"]["axis"] for r in ok if W.interference(r)["flagged"]]
            if not include_flagged:
                ok = [r for r in ok if not W.interference(r)["flagged"]]
            bad = {ax: r.get("status") for ax, r in got.items() if r.get("status") != "ok"}
            if ok:
                recs[s] = W.aggregate(ok)
            else:
                miss[s] = next(iter(bad.values()), "pending")
            if bad:
                failed[s] = bad
            if fl:
                flagged[s] = fl
        if not recs and not failed:
            continue
        any_rec = next(iter(recs.values()), None)
        x, label, tick = _x_label(sweep, sim, n, cp, any_rec)
        out.append(
            dict(
                x=x,
                label=label,
                tick=tick,
                sim=sim,
                n=n,
                cpus=cp,
                lines=lines,
                records=recs,
                missing=miss,
                failed=failed,
                flagged=flagged,
            )
        )
    out.sort(key=lambda r: (r["x"] is None, r["x"] or 0))
    return out


def status_table(records: dict, planned: list | None = None) -> str:
    """A Markdown table of the campaign's runs by sweep and status (``planned``: the plan, default the whole campaign;
    a planned run without a record is pending)."""
    planned = plan() if planned is None else planned
    cols = ("ok", "flagged", "out_of_memory", "error", "timeout", "interrupted", "skipped", "pending")
    head = "| sweep | runs | " + " | ".join(cols) + " |"
    lines = [head, "|---|---:|" + "---:|" * len(cols)]
    for sw in SWEEP_ORDER:
        cs = [c for c in planned if sw in c["sweeps"]]
        n = dict.fromkeys(cols, 0)
        for c in cs:
            r = records.get(c["id"])
            st = "pending" if r is None else r.get("status", "?")
            if st == "ok" and W.interference(r)["flagged"]:
                n["flagged"] += 1
            n[st if st in n else "error"] += 1
        lines.append(f"| {sw} · {SWEEPS[sw]['name']} | {len(cs)} | " + " | ".join(str(n[k]) for k in cols) + " |")
    return (
        "\n".join(lines) + "\n\n(*flagged*: finished, but the monitor saw other processes use the machine; counted in *ok* too.)"
    )


def problems_table(records: dict) -> str:
    """A Markdown table of the runs that did not finish or that the monitor flagged, with the cause; '' when none."""
    out = ["| run | status | cause / interference |", "|---|---|---|"]
    for i, r in sorted(records.items()):
        st = r.get("status")
        if st == "ok" and not W.interference(r)["flagged"]:
            continue
        why = r.get("reason") or "; ".join(W.interference(r)["reasons"]) or ""
        out.append(f"| `{i}` | {st}{' (flagged)' if st == 'ok' else ''} | {why} |")
    return "\n".join(out) if len(out) > 2 else ""


@contextlib.contextmanager
def section(title: str):
    """Run a notebook section, and if its runs are not there yet (or anything else fails), say so in one line instead
    of stopping the notebook."""
    try:
        yield
    except Exception as e:  # noqa: BLE001
        try:
            from IPython.display import Markdown, display

            display(Markdown(f"*{title}: not available yet ({type(e).__name__}: {e}).*"))
        except ImportError:
            print(f"{title}: not available yet ({type(e).__name__}: {e}).")


def mean_or_nan(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.any(np.isfinite(x)) else float("nan")
