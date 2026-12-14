#!/usr/bin/env python
"""The launcher of the scaling campaign of notebooks 4 and 5 (``skewerjax_fs.campaign``): it runs every run of the plan
in a fresh process pinned to its CPUs, on a machine it has checked is quiet, watches the machine while the run goes on,
and stores one record per run.

    python scripts/run_scaling.py plan                       # the runs, their status and a rough time
    python scripts/run_scaling.py check                      # is the machine quiet now? its CPUs and the CPU sets
    python scripts/run_scaling.py smoke                      # a 2-minute test of the whole chain (logs/smoke/, not the results)
    python scripts/run_scaling.py run                        # every pending run, in order (resumable)
    python scripts/run_scaling.py run --sweeps A --lines lya # a subset (filters: --sweeps --sims --sides --axes --lines --cpus --setups --ids)
    python scripts/run_scaling.py status                     # from another terminal: what is running, its stage and progress, what failed and why

Run it in ``screen`` or ``tmux`` (or ``nohup ... &``) so that a closed terminal does not stop it.

**For every run** (``run``):

1. its record is looked up: a run whose record says "ok", "out_of_memory" or "skipped" is not repeated (``--redo-flagged``
   repeats the "ok" runs the monitor flagged; "error", "timeout" and "interrupted" always run again);
2. the dirty pages are flushed (``sync``) and the machine is checked until it is quiet (``monitor.wait_until_quiet``:
   other processes' CPU, the available memory, the GPU, the data disk; ``--max-wait-h``, then the launcher stops);
3. the worker (``python -m skewerjax_fs.sweeps``) starts pinned to the CPUs of its set (``taskset``), with as many
   threads in every pool; ``monitor.InterferenceMonitor`` watches the machine meanwhile, and the worker's stage markers
   and progress are followed (``status`` shows them);
4. its record gets ``environment``: the check before the run, the monitor's summary (``flagged``, the reasons and the
   culprits) and its timeline; a run that fails gets a record too, with its status and ``reason`` (``monitor.diagnose``:
   the memory guard, the OOM killer, a timeout, an exception, the launcher being stopped, and what else used the
   machine). A run the memory guard stops makes the larger n of its setup and line set in sweep A "skipped".

**Which fake_spectra**: ``versions.FS_VERSION`` (``$SKEWERJAX_FS_VERSION``, default ``bee01c8``; each version built in
``external/builds/``), passed on to every worker. Its records go to the folder of that version, so that the versions
never mix: to measure fake_spectra again with another version, ``SKEWERJAX_FS_VERSION=<commit> python
scripts/run_scaling.py run --setups fake_spectra`` (SkewerJAX's records are shared by every version).

**Files** (``--out``, ``--fs-out``, ``--logs``): the records ``results/scaling_v2/<id>.json`` (SkewerJAX) and
``results/fs_<commit>/scaling_v2/<id>.json`` (fake_spectra, ``campaign.fs_results``); in ``logs/scaling_v2/`` (git-ignored)
the log of every run ``<id>.log``, the launcher's ``runs.log``, ``status.md`` and ``status.json`` (rewritten after every
run), ``current.json`` (the run in progress, its stage and progress) and ``launcher.lock`` (one launcher at a time).
The spectra of the runs of ``campaign.SAVE_TAU`` go to ``--skewers-dir`` (default ``results/skewers/``).

Before it starts it warns when the installed codes differ from those of ``skewerjax_fs/versions.py``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from skewerjax_fs import campaign as C  # noqa: E402
from skewerjax_fs import monitor as M  # noqa: E402
from skewerjax_fs import sweeps as W  # noqa: E402
from skewerjax_fs.measure import RECORD_PREFIX, worker_env  # noqa: E402
from skewerjax_fs.versions import FS_VERSION, fs_env  # noqa: E402

DONE = ("ok", "out_of_memory", "skipped")
STOP = {"flag": False, "signal": None}
CURRENT = {"proc": None}  # the worker in progress (the signal handler stops it)


# --------------------------------------------------------------------------- small helpers
def load(out: Path, rid: str):
    p = out / f"{rid}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def save_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), default=str))
    os.replace(tmp, path)


def log_line(logs: Path, text: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(logs / "runs.log", "a") as f:
        f.write(line + "\n")


def fmt_h(s) -> str:
    if s is None:
        return "?"
    s = float(s)
    return f"{s / 3600:.1f} h" if s >= 5400 else f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


def is_done(r, redo_flagged: bool) -> bool:
    if r is None or r.get("status") not in DONE:
        return False
    return not (redo_flagged and r.get("status") == "ok" and W.interference(r)["flagged"])


def limits_from(a) -> M.Limits:
    return M.Limits(
        others_cpu_cores=a.max_others_cores,
        min_avail_GB=a.min_avail_gb,
        gpu_util_pct=a.max_gpu_util,
        disk_MBps=a.max_disk_mbps,
        sustain_s=a.sustain_s,
    )


# --------------------------------------------------------------------------- one run
def run_one(c: dict, a, out: Path, logs: Path, lim: M.Limits, device, preflight: dict) -> dict:
    """One run in a fresh process pinned to its CPUs, watched by the monitor; its record (or a failure record), saved."""
    cpus = c.get("cpu_list")
    platforms = "cuda,cpu" if c["setup"] == "skewerjax_gpu" else "cpu"
    py = [sys.executable, "-u", "-m", "skewerjax_fs.sweeps", json.dumps(c), "--data", a.data]
    cmd = (["taskset", "-c", ",".join(map(str, cpus))] + py) if cpus is not None else py
    env = fs_env(env=worker_env(platforms, threads=len(cpus) if cpus is not None else None))  # this FS_VERSION
    log_path = logs / f"{c['id']}.log"
    t0 = time.time()
    status, guard, rec, stage, progress = "error", None, None, None, None
    current = dict(
        id=c["id"],
        launcher_pid=os.getpid(),
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        t0=t0,
        estimate_s=C.estimate_s(c),
        stage=None,
        progress=None,
    )
    save_json(logs / "current.json", current)
    with open(log_path, "w") as lf:
        lf.write(
            f"# {' '.join(cmd[:-3])} <config> --data {a.data}\n# config {json.dumps(c)}\n# started {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        lf.flush()
        p = subprocess.Popen(
            cmd, env=env, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
        )
        CURRENT["proc"] = p
        current["pid"] = p.pid
        mon = M.InterferenceMonitor(
            p.pid, lim, device=device, cpus=cpus, uses_gpu=c["setup"] == "skewerjax_gpu", exclude={os.getpid()}
        )
        mon.start()
        timed_out = threading.Event()

        def kill():
            timed_out.set()
            with _quiet():
                os.killpg(p.pid, signal.SIGKILL)

        timer = threading.Timer(a.timeout_h * 3600, kill)
        timer.start()
        last_write = 0.0
        try:
            for line in p.stdout:
                if STOP["flag"]:
                    break
                if line.startswith(RECORD_PREFIX):
                    rec = json.loads(line[len(RECORD_PREFIX) :])
                    lf.write(f"# record received ({len(line) / 1e6:.1f} MB)\n")
                    continue
                if line.startswith(W.GUARD_PREFIX):
                    guard = json.loads(line[len(W.GUARD_PREFIX) :])
                if line.startswith(W.MARK_PREFIX):
                    stage = line[len(W.MARK_PREFIX) :].split(maxsplit=1)[-1].strip()
                    mon.stage = stage
                elif line.startswith(W.PROGRESS_PREFIX):
                    progress = line[len(W.PROGRESS_PREFIX) :].strip()
                lf.write(line)
                now = time.time()
                if now - last_write > 2.0:  # current.json, at most every 2 s
                    current.update(stage=stage, progress=progress, elapsed_s=round(now - t0, 1))
                    save_json(logs / "current.json", current)
                    lf.flush()
                    last_write = now
            if STOP["flag"]:
                with _quiet():
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with _quiet():
                        os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        finally:
            timer.cancel()
            if p.poll() is None:
                with _quiet():
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            CURRENT["proc"] = None
            mon.stop()
        lf.write(f"# exit {p.returncode} after {time.time() - t0:.0f} s\n")
    summary = mon.summary()
    environment = dict(
        preflight=preflight,
        monitor=summary,
        monitor_timeline=mon.timeline(),
        cpu_set=dict(name=c["cpus"], cpus=cpus, threads=len(cpus) if cpus is not None else None),
        launcher=dict(
            seconds=round(time.time() - t0, 1),
            log=str(log_path.relative_to(REPO)) if log_path.is_relative_to(REPO) else str(log_path),
            host=os.uname().nodename,
        ),
    )
    if rec is not None and p.returncode == 0 and not STOP["flag"]:
        rec["environment"] = environment
        save_json(out / f"{c['id']}.json", rec)
        return rec
    if STOP["flag"]:
        status = "interrupted"
    elif timed_out.is_set():
        status = "timeout"
    elif p.returncode == W.GUARD_EXIT or guard is not None:
        status = "out_of_memory"
    tail = ""
    try:
        tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-60:])
    except OSError:
        pass
    reason = M.diagnose(status, p.returncode, guard=guard, monitor=summary, log_tail=tail, timeout_h=a.timeout_h, stage=stage)
    rec = dict(
        id=c["id"],
        config=c,
        status=status,
        date=time.strftime("%Y-%m-%d %H:%M"),
        exit_code=p.returncode,
        seconds=round(time.time() - t0, 1),
        stage=stage,
        progress=progress,
        guard=guard,
        reason=reason,
        environment=environment,
    )
    save_json(out / f"{c['id']}.json", rec)
    return rec


class _quiet:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return exc[0] is not None and issubclass(exc[0], (ProcessLookupError, PermissionError, OSError))


# --------------------------------------------------------------------------- the status files
def write_status(out: Path, logs: Path, planned: list):
    recs = {c["id"]: load(out, c["id"]) for c in planned}
    rows = ["| run | sweeps | status | wall | flagged | note |", "|---|---|---|---:|---|---|"]
    js = []
    for c in planned:
        r = recs[c["id"]]
        st = "pending" if r is None else r["status"]
        fl = bool(r and r.get("status") == "ok" and W.interference(r)["flagged"])
        note = "" if r is None else (r.get("reason") or "; ".join(W.interference(r)["reasons"]) or "")
        wall = None if r is None else r.get("wall_s") or r.get("seconds")
        rows.append(
            f"| {c['id']} | {','.join(c['sweeps'])} | {st} | {fmt_h(wall) if wall else ''} | {'yes' if fl else ''} | {note} |"
        )
        js.append(dict(id=c["id"], sweeps=c["sweeps"], status=st, flagged=fl, wall_s=wall, note=note, estimate_s=C.estimate_s(c)))
    (logs / "status.md").write_text(f"# Scaling campaign, {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(rows) + "\n")
    save_json(logs / "status.json", dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), runs=js))


# --------------------------------------------------------------------------- the commands
def selected(a, topo=None) -> list:
    return C.plan(
        a.sweeps,
        sims=a.sims,
        sides=a.sides,
        axes=a.axes,
        lines=a.lines,
        cpus=a.cpus,
        setups=a.setups,
        ids=a.ids,
        save_dir=a.skewers_dir,
        topo=topo,
    )


def cmd_plan(a) -> int:
    out = C.RecordDirs(a.out, a.fs_out)
    planned = selected(a)
    tot = rem = 0.0
    unknown = 0
    by = {}
    for c in planned:
        r = load(out, c["id"])
        st = "pending" if r is None else r["status"]
        if st == "ok" and W.interference(r)["flagged"]:
            st = "ok (flagged)"
        e = C.estimate_s(c)
        if e is None:
            unknown += 1
        else:
            tot += e
            if not is_done(r, a.redo_flagged):
                rem += e
        by.setdefault(("+".join(c["sweeps"])), {}).setdefault(st, 0)
        by["+".join(c["sweeps"])][st] += 1
        if a.list:
            print(
                f"{c['id']:<52} {'+'.join(c['sweeps']):<6} {st:<14} ~{fmt_h(e):>7}" + ("  [saves tau]" if c["save_tau"] else "")
            )
    print(f"\n{len(planned)} runs (records in {out}):")
    for k, v in by.items():
        print(f"  sweep {k:<6} " + ", ".join(f"{s} {n}" for s, n in sorted(v.items())))
    print(
        f"rough machine time: {fmt_h(tot)} in all, {fmt_h(rem)} still to run"
        + (f" ({unknown} runs without an estimate)" if unknown else "")
    )
    print("(estimates from the first campaign's records, campaign.estimate_s: a guide, not a prediction)")
    return 0


def prerequisites(a) -> None:
    """What the runs need besides the codes (``tests/check.py`` checks those): reported, never a failure."""
    import shutil

    from skewerjax.utils.paths import DATA_DIR

    try:
        import pynvml  # noqa: F401

        print("[OK]   NVML (nvidia-ml-py): the GPU runs record their device memory")
    except ImportError:
        print("[WARN] no NVML (pip install nvidia-ml-py): the GPU runs record no device memory, and the GPU is not watched")
    for tool, why in (("taskset", "pins every run to the CPUs of its set"), ("fincore", "measures the page cache before a run")):
        print(
            f"[OK]   {tool} (util-linux): {why}"
            if shutil.which(tool)
            else f"[WARN] no {tool} (util-linux): the launcher {why[:-1]}s nothing"
        )
    probe = "import jax; print(sum(d.platform == 'gpu' for d in jax.devices()))"
    try:
        p = subprocess.run([sys.executable, "-c", probe], env=worker_env("cuda,cpu"), capture_output=True, text=True, timeout=180)
        n_gpu = int(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else 0
    except (OSError, subprocess.SubprocessError, ValueError):
        n_gpu = 0
    print(
        f"[OK]   JAX sees {n_gpu} GPU(s): the skewerjax_gpu runs can run"
        if n_gpu
        else "[WARN] JAX sees no GPU: only the fake_spectra and skewerjax_cpu runs can run"
    )
    data = Path(a.data) if a.data else DATA_DIR
    sims = sorted({c["sim"] for c in C.plan()})
    have = [s for s in sims if (data / s / f"snapdir_{W.SNAP:03d}").is_dir()]
    print(
        f"[{'OK]  ' if len(have) == len(sims) else 'WARN]'} snapshot {W.SNAP} in {data}: {', '.join(have) or 'none'} "
        f"(the runs use {', '.join(sims)})"
    )


def cmd_check(a) -> int:
    prerequisites(a)
    print()
    topo = C.cpu_topology()
    print(
        f"CPUs: {len(topo['online'])} logical, {len(topo['cores'])} physical cores; hybrid: {topo['hybrid']} "
        f"({len(topo['p_cores'])} performance cores x {len(topo['p_cores'][0]) if topo['p_cores'] else '?'} threads, {len(topo['e_cores'])} efficiency cores)"
    )
    print(C.cpu_sets_table(topo))
    dev = M.data_device(a.data)
    st = M.machine_state(limits_from(a), device=dev)
    print(f"\nthe machine now ({st['time']}): {'QUIET' if st['quiet'] else 'NOT QUIET'}")
    for b in st["blockers"]:
        print(f"  - {b}")
    print(
        f"  other processes: {st['others_cpu_cores']:.2f} cores; busiest: "
        + ", ".join(f"{t['name']} ({t['user']}) {t['cores']:.2f}" for t in st["top"][:3])
    )
    print(
        f"  memory: {st['avail_GB']:.0f} of {st['total_GB']:.0f} GB available, swap {st['swap_used_GB']:.1f} GB; load {st['load_avg']}"
    )
    g = st["gpu"]
    print(
        "  GPU: "
        + (
            f"{g['util_pct']:.0f} % busy, {g['used_MB']:.0f} MB used, other compute processes {g['foreign_MB'] or 'none'}"
            if g["available"]
            else "not watched (no NVML)"
        )
    )
    print(f"  data disk {dev}: {st['disk']['MBps']:.1f} MB/s; users logged in: {', '.join(st['users'])}")
    return 0 if st["quiet"] else 1


def cmd_status(a) -> int:
    out, logs = C.RecordDirs(a.out, a.fs_out), Path(a.logs)
    planned = selected(a)
    recs = {c["id"]: load(out, c["id"]) for c in planned}
    print(C.status_table({k: v for k, v in recs.items() if v is not None}, planned).replace("\n\n(", "\n("))
    cur = None
    try:
        cur = json.loads((logs / "current.json").read_text())
    except (OSError, json.JSONDecodeError):
        pass
    alive = False
    if cur:
        try:
            os.kill(int(cur.get("launcher_pid", -1)), 0)
            alive = True
        except (OSError, ValueError):
            pass
    print()
    if cur and alive and cur.get("pid"):
        el = time.time() - float(cur.get("t0", time.time()))
        print(
            f"running: {cur['id']} (pid {cur.get('pid')}), for {fmt_h(el)} of ~{fmt_h(cur.get('estimate_s'))}; stage {cur.get('stage')!r}, progress {cur.get('progress') or '-'}"
        )
    elif cur and alive and cur.get("next"):
        print(
            f"launcher alive (pid {cur['launcher_pid']}): checking the machine before {cur['next']} (since {cur.get('waiting_since')}; runs.log says why it waits)"
        )
    elif cur and alive:
        print(f"launcher alive (pid {cur['launcher_pid']}), between runs (last: {cur.get('last')}, {cur.get('last_status')})")
    else:
        print("no launcher running")
    rem = sum(C.estimate_s(c) or 0 for c in planned if not is_done(recs[c["id"]], False))
    print(f"still to run: {sum(not is_done(recs[c['id']], False) for c in planned)} runs, ~{fmt_h(rem)} (rough)")
    bad = C.problems_table({k: v for k, v in recs.items() if v is not None})
    if bad:
        print("\nruns that failed or were flagged:\n" + bad)
    try:
        tail = (logs / "runs.log").read_text().splitlines()[-a.tail :]
        print("\nlast lines of runs.log:\n" + "\n".join(tail))
    except OSError:
        pass
    return 0


def _handle(sig, _frame):
    """Ctrl-C, SIGTERM, SIGHUP: stop the worker in progress (its process group) and the launcher after it; the run is
    stored as 'interrupted'."""
    STOP["flag"], STOP["signal"] = True, sig
    p = CURRENT["proc"]
    if p is not None and p.poll() is None:
        with _quiet():
            os.killpg(p.pid, signal.SIGTERM)


def cmd_run(a, planned=None) -> int:
    out, logs = C.RecordDirs(a.out, a.fs_out), Path(a.logs)
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    lock = open(logs / "launcher.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.seek(0)
        print(f"another launcher holds {logs / 'launcher.lock'} ({lock.read().strip()}): one at a time.", file=sys.stderr)
        return 2
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lock.flush()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _handle)
    from skewerjax_fs.versions import compare

    for level, text in compare():
        if level != "ok":
            log_line(logs, f"WARNING (versions): {text}")
    topo = C.cpu_topology()
    planned = selected(a, topo) if planned is None else planned
    missing = [c["id"] for c in planned if c["cpus"] != "all" and c.get("cpu_list") is None]
    if missing:
        log_line(logs, f"{len(missing)} runs need CPU sets this machine has not (e.g. {missing[0]}): they are left out")
        planned = [c for c in planned if c["id"] not in set(missing)]
    lim, dev = limits_from(a), M.data_device(a.data)
    log_line(
        logs,
        f"launcher pid {os.getpid()}: {len(planned)} runs selected, fake_spectra {FS_VERSION}, records in {out}, data disk {dev}",
    )
    failed = set()  # (setup, lines) that ran out of memory in sweep A: its larger n are skipped
    code = 0
    for c in planned:
        if STOP["flag"]:
            break
        write_status(out, logs, planned)
        r = load(out, c["id"])
        if r is not None and r.get("status") == "out_of_memory" and "A" in c["sweeps"]:
            failed.add((c["setup"], c["lines"]))
        if is_done(r, a.redo_flagged):
            continue
        if "A" in c["sweeps"] and (c["setup"], c["lines"]) in failed and c["n"] > 0:
            save_json(
                out / f"{c['id']}.json",
                dict(
                    id=c["id"],
                    config=c,
                    status="skipped",
                    date=time.strftime("%Y-%m-%d %H:%M"),
                    reason=f"{c['setup']} ran out of memory at a smaller n of sweep A ({c['lines']})",
                ),
            )
            log_line(logs, f"{c['id']}: skipped (a smaller n ran out of memory)")
            continue
        if a.dry_run:
            print(f"would run {c['id']}")
            continue
        save_json(
            logs / "current.json", dict(launcher_pid=os.getpid(), next=c["id"], waiting_since=time.strftime("%Y-%m-%d %H:%M:%S"))
        )
        os.sync()
        time.sleep(a.settle_s)
        pre = M.wait_until_quiet(
            lim,
            max_wait_s=a.max_wait_h * 3600,
            poll_s=a.poll_s,
            exclude={os.getpid()},
            device=dev,
            log=lambda t: log_line(logs, t),
        )
        if STOP["flag"]:
            break
        if not pre["quiet"]:
            log_line(
                logs,
                f"STOPPED: the machine was not quiet for {a.max_wait_h} h before {c['id']}: {'; '.join(pre['state']['blockers'])}",
            )
            code = 3
            break
        pre_small = dict(
            waited_s=pre["waited_s"],
            checks=pre["checks"],
            blockers_seen=pre["blockers_seen"],
            state={k: v for k, v in pre["state"].items() if k != "users"},
        )
        log_line(
            logs,
            f"{c['id']}: running (~{fmt_h(C.estimate_s(c))}"
            + (f", after waiting {fmt_h(pre['waited_s'])}" if pre["waited_s"] > 60 else "")
            + ")",
        )
        r = run_one(c, a, out, logs, lim, dev, pre_small)
        save_json(logs / "current.json", dict(launcher_pid=os.getpid(), last=c["id"], last_status=r["status"]))
        if r["status"] == "ok":
            fl = W.interference(r)
            log_line(
                logs,
                f"{c['id']}: ok in {fmt_h(r.get('wall_s'))}, peak {r['peak']['anon_GB']:.1f} GB"
                + (f" -- FLAGGED: {'; '.join(fl['reasons'])}" if fl["flagged"] else "")
                + (
                    f"; tau saved to {r['saved'].get('path')}"
                    if r.get("saved", {}).get("path")
                    else (f"; saving failed: {r['saved'].get('error')}" if r.get("saved") else "")
                ),
            )
        else:
            log_line(logs, f"{c['id']}: {r['status'].upper()} -- {r.get('reason')}")
            if r["status"] == "out_of_memory" and "A" in c["sweeps"]:
                failed.add((c["setup"], c["lines"]))
    write_status(out, logs, planned)
    with _quiet():
        (logs / "current.json").unlink()
    if STOP["flag"]:
        log_line(
            logs, f"stopped by signal {STOP['signal']}: the run in progress is stored as 'interrupted' and runs again next time"
        )
        code = 130
    else:
        log_line(logs, "done" if code == 0 else "stopped")
    fcntl.flock(lock, fcntl.LOCK_UN)
    return code


def cmd_smoke(a) -> int:
    """A quick test of the whole chain on TNG50-4 (8 x 8 skewers along y, both line sets, every setup, every CPU and
    P4, one saving): the worker, the pinning, the monitor, the records, the status files. Into ``logs/smoke/``."""
    topo = C.cpu_topology()
    base = Path(a.logs).parent / "smoke"
    a.out, a.logs = str(base / "results"), str(base / "logs")
    a.fs_out = str(base / "results" / f"fs_{FS_VERSION}")
    a.skewers_dir = str(base / "skewers")
    planned = []
    for cp in ("all", "P4"):
        try:
            cl = C.cpu_set(cp, topo)
        except ValueError:
            continue
        for ln in C.LINE_SETS:
            for setup in W.SETUPS:
                planned.append(
                    W.run_config(
                        "TNG50-4",
                        8,
                        setup,
                        "y",
                        lines=ln,
                        cpus=cp,
                        cpu_list=cl,
                        order=C.FS_ORDER,
                        save_tau=(setup == "skewerjax_gpu" and ln == "lya_si3" and cp == "all"),
                        save_dir=a.skewers_dir,
                        sweeps=["smoke"],
                    )
                )
    a.timeout_h = min(a.timeout_h, 0.5)
    print(f"smoke test: {len(planned)} runs into {base}")
    return cmd_run(a, planned)


def main(argv=None) -> int:
    from skewerjax.utils.paths import DATA_DIR

    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=str(C.RESULTS), help="SkewerJAX's records (default results/scaling_v2)")
    common.add_argument(
        "--fs-out", default=str(C.fs_results()), help=f"fake_spectra's records (default results/fs_{FS_VERSION}/scaling_v2)"
    )
    common.add_argument("--logs", default=str(C.LOGS), help="the logs and status files (default logs/scaling_v2)")
    common.add_argument("--data", default=str(DATA_DIR), help="the simulations ($SKEWERJAX_DATA)")
    common.add_argument("--skewers-dir", default=str(C.SKEWERS), help="where the runs of campaign.SAVE_TAU keep their spectra")
    common.add_argument("--sweeps", nargs="+", default=list(C.SWEEP_ORDER), choices=C.SWEEP_ORDER)
    common.add_argument("--sims", nargs="+")
    common.add_argument("--sides", nargs="+", type=int)
    common.add_argument("--axes", nargs="+", choices=list(W.AXES))
    common.add_argument("--lines", nargs="+", choices=list(W.LINE_SETS))
    common.add_argument("--cpus", nargs="+", choices=list(C.CPU_SETS))
    common.add_argument("--setups", nargs="+", choices=W.SETUPS)
    common.add_argument("--ids", nargs="+", help="shell patterns of run ids, e.g. 'TNG50-2_n0512_*_gpu'")
    common.add_argument("--redo-flagged", action="store_true", help="run again the 'ok' runs the monitor flagged")
    lim = argparse.ArgumentParser(add_help=False)
    d = M.Limits()
    lim.add_argument("--max-others-cores", type=float, default=d.others_cpu_cores, help="other processes' CPU, cores")
    lim.add_argument("--min-avail-gb", type=float, default=d.min_avail_GB, help="available memory before a run")
    lim.add_argument(
        "--max-gpu-util", type=float, default=d.gpu_util_pct, help="GPU utilisation before a run (and during a CPU run), %%"
    )
    lim.add_argument("--max-disk-mbps", type=float, default=d.disk_MBps, help="others' traffic on the data disk, MB/s")
    lim.add_argument("--sustain-s", type=float, default=d.sustain_s, help="seconds over a limit that make an interference")
    runp = argparse.ArgumentParser(add_help=False)
    runp.add_argument("--timeout-h", type=float, default=12.0, help="a run longer than this is killed")
    runp.add_argument("--max-wait-h", type=float, default=6.0, help="how long to wait for a quiet machine before stopping")
    runp.add_argument("--poll-s", type=float, default=60.0, help="how often to check while waiting")
    runp.add_argument("--settle-s", type=float, default=5.0, help="seconds between runs, after sync")
    runp.add_argument("--dry-run", action="store_true", help="say what would run, run nothing")
    p = sub.add_parser("plan", parents=[common], help="the runs, their status, a rough time")
    p.add_argument("--list", action="store_true", help="one line per run")
    sub.add_parser("check", parents=[common, lim], help="is the machine quiet now? the CPU sets")
    sub.add_parser("run", parents=[common, lim, runp], help="run every pending run of the selection")
    p = sub.add_parser("status", parents=[common], help="the campaign's progress, the run in progress, failures")
    p.add_argument("--tail", type=int, default=8, help="lines of runs.log to show")
    sub.add_parser("smoke", parents=[common, lim, runp], help="a quick test of the whole chain (logs/smoke/)")
    a = ap.parse_args(argv)
    return dict(plan=cmd_plan, check=cmd_check, run=cmd_run, status=cmd_status, smoke=cmd_smoke)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
