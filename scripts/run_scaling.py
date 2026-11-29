#!/usr/bin/env python
"""Launch the scaling sweeps of notebooks 3 and 4 on this machine and store one record per run (``skewerjax_fs.sweeps``).

    python scripts/run_scaling.py                      # both sweeps, every pending run
    python scripts/run_scaling.py --sweep 1 --sides 2 4 --axes y --dry-run

Every configuration is run once along each axis of the box (``--axes``, default x, y, z: the skewers along that axis);
the notebooks average the three runs.

* **sweep 1**: TNG50-2, n = 2, 4, ..., 1024 skewers per side, the three setups (fake_spectra, SkewerJAX on the CPU and
  on the GPU);
* **sweep 2**: TNG50-4, TNG50-3 (and TNG50-2: sweep 1's runs) at each n of ``--sides2`` (default 512 and 1024) at which
  sweep 1 ran every setup.

The runs go by n ascending: sweep 1 at n along every axis, then sweep 2 at n if n is one of its sides; so the smaller
configurations are complete before the larger ones start. Every run is a fresh process (``python -m
skewerjax_fs.sweeps``); its output goes to ``<logs>/<id>.log`` and its record to ``<out>/<id>.json`` (written at the
end, atomically). **Resumable**: a run whose record exists with status "ok", "out_of_memory" or "skipped" is not
repeated; a failed one ("error", "timeout") is run again. A run that the memory guard stops is stored as
"out_of_memory" with the stage and the memory at that moment, and the larger n of that setup in sweep 1 are stored as
"skipped", with the reason. ``<logs>/status.md`` is rewritten after every run. Defaults: ``--out results/scaling``,
``--logs logs/scaling``. Before it starts, it warns when the installed codes differ from those of the stored records
(``skewerjax_fs.versions.compare``, as ``tests/check.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from skewerjax_fs import sweeps as W  # noqa: E402
from skewerjax_fs.measure import RECORD_PREFIX, worker_env  # noqa: E402
from skewerjax_fs.versions import compare  # noqa: E402

DONE = ("ok", "out_of_memory", "skipped")


def load(out: Path, rid: str):
    p = out / f"{rid}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def save(out: Path, rec: dict):
    p = out / f"{rec['id']}.json"
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, separators=(",", ":"))
    os.replace(tmp, p)


def log_line(logs: Path, text: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(logs / "runs.log", "a") as f:
        f.write(line + "\n")


def run_one(c: dict, data: str, out: Path, logs: Path, timeout_s: float) -> dict:
    """One run in a fresh process; its record (or a failure record) saved and returned."""
    platforms = "cuda,cpu" if c["setup"] == "skewerjax_gpu" else "cpu"
    cmd = [sys.executable, "-u", "-m", "skewerjax_fs.sweeps", json.dumps(c), "--data", data]
    t0 = time.time()
    log_path = logs / f"{c['id']}.log"
    status, guard, rec = "error", None, None
    with open(log_path, "w") as lf:
        lf.write(f"# {' '.join(cmd)}\n# started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        lf.flush()
        p = subprocess.Popen(
            cmd, env=worker_env(platforms), cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        timer = threading.Timer(timeout_s, p.kill)  # a run longer than the timeout is killed, even when it prints nothing
        timer.start()
        try:
            for line in p.stdout:
                if line.startswith(RECORD_PREFIX):
                    rec = json.loads(line[len(RECORD_PREFIX) :])
                    lf.write(f"# record received ({len(line) / 1e6:.1f} MB)\n")
                    continue
                if line.startswith(W.GUARD_PREFIX):
                    guard = json.loads(line[len(W.GUARD_PREFIX) :])
                lf.write(line)
                lf.flush()
            p.wait()
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
        if time.time() - t0 >= timeout_s and rec is None:
            status = "timeout"
        lf.write(f"# exit {p.returncode} after {time.time() - t0:.0f} s\n")
    if rec is not None and p.returncode == 0:
        rec["launcher"] = dict(
            seconds=time.time() - t0, log=str(log_path.relative_to(REPO)) if log_path.is_relative_to(REPO) else str(log_path)
        )
        save(out, rec)
        return rec
    if p.returncode == W.GUARD_EXIT or guard is not None:
        status = "out_of_memory"
    rec = dict(
        id=c["id"],
        config=c,
        status=status,
        date=time.strftime("%Y-%m-%d %H:%M"),
        exit_code=p.returncode,
        seconds=time.time() - t0,
        guard=guard,
        reason=(
            f"the memory guard stopped it in stage {guard['stage']!r}: available memory {guard['avail_GB']:.1f} GB "
            f"< {guard['guard_GB']} GB, the process at {guard['anon_GB']:.1f} GB anonymous"
        )
        if guard
        else f"exit {p.returncode}; see {log_path.name}",
        log=str(log_path),
    )
    save(out, rec)
    return rec


def write_status(out: Path, logs: Path, plan: list):
    rows = ["| run | status | wall [s] | peak anon [GB] | peak GPU [GB] | note |", "|---|---|---:|---:|---:|---|"]
    for c in plan:
        r = load(out, c["id"])
        if r is None:
            rows.append(f"| {c['id']} | pending | | | | |")
            continue
        pk = r.get("peak") or {}
        f = lambda x: "" if x is None else f"{x:.2f}"  # noqa: E731
        rows.append(
            f"| {c['id']} | {r['status']} | {f(r.get('wall_s'))} | {f(pk.get('anon_GB'))} | {f(pk.get('gpu_GB'))} | {r.get('reason', '')} |"
        )
    (logs / "status.md").write_text(f"# Scaling runs, {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(rows) + "\n")


def run_plan(plan: list, out: Path, logs: Path, data: str, timeout_s: float, everything: list, failed: set | None = None):
    """Run the configurations of ``plan`` in order (the finished ones kept); ``failed``: the setups of sweep 1 that ran out
    of memory, whose larger n are stored as skipped (updated)."""
    for c in plan:
        write_status(out, logs, everything)
        r = load(out, c["id"])
        if r is not None and r["status"] in DONE:
            if failed is not None and r["status"] == "out_of_memory":
                failed.add(c["setup"])
            if r["status"] == "ok" and not set(c["sweeps"]) <= set(r["config"].get("sweeps", [])):  # a run shared by both sweeps
                r["config"]["sweeps"] = sorted(set(r["config"].get("sweeps", [])) | set(c["sweeps"]))
                save(out, r)
            continue
        if failed is not None and c["setup"] in failed:
            save(
                out,
                dict(
                    id=c["id"],
                    config=c,
                    status="skipped",
                    date=time.strftime("%Y-%m-%d %H:%M"),
                    reason=f"{c['setup']} ran out of memory at a smaller n of sweep 1",
                ),
            )
            log_line(logs, f"{c['id']}: skipped (a smaller n ran out of memory)")
            continue
        log_line(logs, f"{c['id']}: running")
        r = run_one(c, data, out, logs, timeout_s)
        log_line(
            logs,
            f"{c['id']}: {r['status']}"
            + (
                f" in {r.get('wall_s', 0):.0f} s, peak anon {r['peak']['anon_GB']:.1f} GB"
                if r["status"] == "ok"
                else f" ({r.get('reason')})"
            ),
        )
    write_status(out, logs, everything)


def main(argv=None):
    from skewerjax.utils.paths import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", choices=("1", "2", "all"), default="all")
    ap.add_argument("--sides", type=int, nargs="+", default=list(W.SIDES), help="sweep 1's n")
    ap.add_argument("--sides2", type=int, nargs="+", default=list(W.SIDES2), help="sweep 2's n (where sweep 1 ran every setup)")
    ap.add_argument("--axes", nargs="+", default=["y", "x", "z"], choices=list(W.AXES))
    ap.add_argument("--setups", nargs="+", default=list(W.SETUPS), choices=W.SETUPS)
    ap.add_argument(
        "--sims",
        nargs="+",
        default=[s for s in W.SIMULATIONS if s != W.SWEEP1_SIM],
        help="sweep 2's simulations besides sweep 1's",
    )
    ap.add_argument("--out", default=str(REPO / "results" / "scaling"))
    ap.add_argument("--logs", default=str(REPO / "logs" / "scaling"), help="runs.log, status.md and one log per run")
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--timeout-h", type=float, default=8.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out, logs = Path(a.out), Path(a.logs)
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    setups = [s for s in ("skewerjax_cpu", "skewerjax_gpu", "fake_spectra") if s in a.setups]
    do1, do2 = a.sweep in ("1", "all"), a.sweep in ("2", "all")
    sides = sorted(set(a.sides if do1 else []) | set(a.sides2 if do2 else []))

    def plan1(n):
        return [W.run_config(W.SWEEP1_SIM, n, s, ax, sweeps=[1]) for ax in a.axes for s in setups] if do1 and n in a.sides else []

    def plan2(n):
        if not (do2 and n in a.sides2):
            return []
        return [W.run_config(sim, n, s, ax, sweeps=[2]) for sim in a.sims for ax in a.axes for s in setups] + [
            W.run_config(W.SWEEP1_SIM, n, s, ax, sweeps=[2]) for ax in a.axes for s in setups
        ]

    everything = list({c["id"]: c for n in sides for c in plan1(n) + plan2(n)}.values())  # sweep 2's TNG50-2 runs are sweep 1's
    if a.dry_run:
        for c in everything:
            r = load(out, c["id"])
            print(c["id"], "->", r["status"] if r else "pending")
        return
    log_line(logs, f"plan: n = {sides}, axes {a.axes}, {len(everything)} runs")
    for level, text in compare():  # the installed codes against those of the stored records (tests/check.py)
        if level != "ok":
            log_line(logs, f"WARNING: {text}: the new runs need not be comparable with the stored records")
    failed = set()
    for n in sides:
        run_plan(plan1(n), out, logs, a.data, a.timeout_h * 3600, everything, failed)
        if plan2(n):
            if n not in W.sweep1_sides_ok(W.load_records(out)):
                log_line(logs, f"sweep 2 at n = {n}: not run, sweep 1 did not run every setup at this n")
                continue
            log_line(logs, f"sweep 2 at n = {n}")
            run_plan(plan2(n), out, logs, a.data, a.timeout_h * 3600, everything)
    log_line(logs, "all done")


if __name__ == "__main__":
    main()
