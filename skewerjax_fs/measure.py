"""The measurement tools of a run (``sweeps.run``) and of its launcher (``scripts/run_scaling.py``): the cold page cache,
the memory sampler, the description of the machine, and the record on the worker's last line of output.

* **Cold page cache** (``evict_page_cache``, ``cache_state``): before the measured run the snapshot's files are dropped
  from the page cache (``posix_fadvise(DONTNEED)``: a hint to the kernel, nothing is written), so that every code reads
  the snapshot from the disk; ``cache_state`` gives the fraction still resident (``fincore``), stored in the record.
* **Memory sampler** (``ProcessSampler``, a daemon thread of the measured process, every 0.05 s): from
  ``/proc/self/status`` ``RssAnon`` (anonymous memory: what the code allocates), ``RssFile`` (file-backed pages mapped
  by the process: the memory-mapped reads, reclaimable), ``RssShmem`` and ``VmHWM``; the system's ``MemAvailable``; the
  process's CPU time (``/proc/self/stat``) and the bytes it made the kernel read from the disk (``/proc/self/io``);
  for a GPU run, the process's device memory from NVML (``nvidia-ml-py``: the CUDA context included). ``mark(name)``
  records a stage marker (and JAX's ``memory_stats()`` of the GPU); ``stage_peaks`` gives the peaks between markers.
* **The worker's environment and record** (``worker_env``, ``machine_metadata``, ``emit_record``): every run is a fresh
  process with as many OpenMP, numba and BLAS threads as the CPUs of its set (32 for "all"), the GPU without
  preallocation and no persistent compilation cache; it prints its record as JSON on its last line, after
  ``RECORD_PREFIX``.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

RECORD_PREFIX = "SKEWERJAX_FS_RECORD "


# --------------------------------------------------------------------------- the page cache


def evict_page_cache(snapdir) -> int:
    """Drop the snapshot's files from the page cache (``posix_fadvise(DONTNEED)``: a hint to the kernel, nothing is
    written; pages mapped by a process stay): the cold protocol. Returns the number of files."""
    n = 0
    for p in sorted(Path(snapdir).glob("*.hdf5")):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        finally:
            os.close(fd)
    return n


def cache_state(snapdir) -> float:
    """The fraction of the snapshot's files resident in the page cache (``fincore``; NaN without it)."""
    files = sorted(Path(snapdir).glob("*.hdf5"))
    if not files or shutil.which("fincore") is None:
        return float("nan")
    out = subprocess.run(["fincore", "-b", "-n", "-o", "RES,SIZE", *map(str, files)], capture_output=True, text=True).stdout
    res = size = 0
    for line in out.splitlines():
        p = line.split()
        if len(p) == 2:
            res, size = res + int(p[0]), size + int(p[1])
    return res / size if size else float("nan")


# --------------------------------------------------------------------------- /proc and NVML
STATUS_FIELDS = ("RssAnon", "RssFile", "RssShmem", "VmHWM", "VmRSS")
MAX_SAMPLES = 6000  # a longer timeline is max-pooled to this many samples per field (the peaks are kept)


def read_status(pid="self") -> dict:
    """{field: bytes} of ``STATUS_FIELDS`` from ``/proc/<pid>/status``."""
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for ln in f:
            k = ln.split(":", 1)[0]
            if k in STATUS_FIELDS:
                out[k] = int(ln.split()[1]) * 1024
    return out


def mem_available() -> int:
    """The system's available memory [bytes] (``MemAvailable`` of ``/proc/meminfo``)."""
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) * 1024
    return -1


_TICK = os.sysconf("SC_CLK_TCK")


def cpu_seconds(pid="self") -> float:
    """The CPU time of a process, user + system, every thread [s] (``/proc/<pid>/stat``)."""
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return (int(parts[11]) + int(parts[12])) / _TICK


def io_read_bytes(pid="self") -> int:
    """The bytes the process made the kernel read from storage (``read_bytes`` of ``/proc/<pid>/io``), or -1."""
    try:
        with open(f"/proc/{pid}/io") as f:
            for ln in f:
                if ln.startswith("read_bytes:"):
                    return int(ln.split()[1])
    except OSError:
        pass
    return -1


class _NVML:
    """The device memory of this process on GPU 0 from NVML (the CUDA context included), or None without NVML."""

    def __init__(self):
        self.h = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.pid = os.getpid()
        except Exception:
            self.h = None

    def used(self) -> float:
        if self.h is None:
            return float("nan")
        try:
            for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h):
                if p.pid == self.pid:
                    return float(p.usedGpuMemory or 0)
            return 0.0
        except Exception:
            return float("nan")


class ProcessSampler:
    """Samples this process every ``dt`` seconds in a daemon thread (module docstring): ``t`` [s since start],
    RssAnon, RssFile, RssShmem, VmHWM [bytes], MemAvailable [bytes], cpu [s, cumulative], read [bytes, cumulative], gpu
    [bytes, NVML; NaN without a GPU]. ``mark(name)`` records a stage marker (and JAX's GPU memory_stats when ``jax_gpu``
    devices are given)."""

    def __init__(self, dt: float = 0.05, gpu: bool = False, jax_gpu=None):
        self.dt = dt
        self.nvml = _NVML() if gpu else None
        self.jax_gpu = list(jax_gpu or [])
        self.t0 = time.perf_counter()
        self.cols = {k: [] for k in ("t", "anon", "file", "shmem", "hwm", "avail", "cpu", "read", "gpu")}
        self.markers, self.jax_stats = [], []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def _sample(self):
        st = read_status()
        row = dict(
            t=self.now(),
            anon=st.get("RssAnon", -1),
            file=st.get("RssFile", -1),
            shmem=st.get("RssShmem", -1),
            hwm=st.get("VmHWM", -1),
            avail=mem_available(),
            cpu=cpu_seconds(),
            read=io_read_bytes(),
            gpu=self.nvml.used() if self.nvml is not None else float("nan"),
        )
        with self._lock:
            for k, v in row.items():
                self.cols[k].append(v)

    def _run(self):
        while not self._stop.wait(self.dt):
            self._sample()

    def mark(self, name: str):
        """A stage marker at this instant (and the JAX memory stats of the GPU, when given)."""
        t = self.now()
        self.markers.append((t, str(name)))
        for d in self.jax_gpu:
            try:
                ms = d.memory_stats()
                self.jax_stats.append(
                    dict(t=t, stage=str(name), bytes_in_use=ms.get("bytes_in_use"), peak_bytes_in_use=ms.get("peak_bytes_in_use"))
                )
            except Exception:
                pass

    def stop(self) -> dict:
        """Stop sampling; returns the timeline (``timeline``)."""
        self._stop.set()
        self._thread.join()
        self._sample()
        return self.timeline()

    def timeline(self, max_samples: int = MAX_SAMPLES) -> dict:
        """The samples as lists (bytes as GB, times in s), max-pooled to at most ``max_samples`` (peaks kept; the
        cumulative columns, cpu and read, keep their last value per bin)."""
        with self._lock:
            c = {k: np.asarray(v, dtype=np.float64) for k, v in self.cols.items()}
        n = c["t"].size
        if n > max_samples:
            edges = np.linspace(0, n, max_samples + 1).astype(np.int64)
            pool = lambda x, f: np.array([f(x[a:b]) for a, b in zip(edges[:-1], edges[1:])])
            c = {k: pool(v, (lambda y: y[-1]) if k in ("t", "cpu", "read") else np.nanmax) for k, v in c.items()}
        GB = 1e-9
        r = lambda x, d: [None if not np.isfinite(y) else round(float(y), d) for y in x]
        return dict(
            t=r(c["t"], 3),
            anon_GB=r(c["anon"] * GB, 4),
            file_GB=r(c["file"] * GB, 4),
            shmem_GB=r(c["shmem"] * GB, 4),
            hwm_GB=r(c["hwm"] * GB, 4),
            avail_GB=r(c["avail"] * GB, 3),
            cpu_s=r(c["cpu"], 2),
            read_GB=r(c["read"] * GB, 4),
            gpu_GB=r(c["gpu"] * GB, 4),
        )


def stage_peaks(timeline: dict, markers: list) -> dict:
    """{stage: {anon_GB, file_GB, gpu_GB, rss_GB: the peak within the stage; t0, t1}} of a sampled timeline, the stages
    between consecutive markers (the last one to the end)."""
    t = np.asarray(timeline["t"], dtype=float)
    out = {}
    marks = list(markers) + [(t[-1] + 1e-9, None)]
    for (t0, name), (t1, _) in zip(marks[:-1], marks[1:]):
        sel = (t >= t0) & (t <= t1)
        if not sel.any():
            sel = np.abs(t - t0) == np.abs(t - t0).min()

        def pk(key):
            x = np.asarray(timeline.get(key) or [np.nan] * t.size, dtype=float)[sel]
            return float(np.nanmax(x)) if np.any(np.isfinite(x)) else float("nan")

        rss = (
            np.asarray(timeline["anon_GB"], float)[sel]
            + np.asarray(timeline["file_GB"], float)[sel]
            + np.asarray(timeline["shmem_GB"], float)[sel]
        )
        prev = out.get(name)
        cur = dict(
            anon_GB=pk("anon_GB"),
            file_GB=pk("file_GB"),
            gpu_GB=pk("gpu_GB"),
            rss_GB=float(np.nanmax(rss)),
            t0=float(t0),
            t1=float(t1),
        )
        if prev is None:
            out[name] = cur
        else:  # a stage entered several times (fake_spectra's per-file stages): the peak over all, the total duration
            out[name] = {k: (max(prev[k], cur[k]) if k.endswith("GB") else prev[k]) for k in prev}
            out[name]["duration_s"] = prev.get("duration_s", prev["t1"] - prev["t0"]) + (t1 - t0)
    for v in out.values():
        v.setdefault("duration_s", v["t1"] - v["t0"])
    return out


# --------------------------------------------------------------------------- the worker process and its record


def worker_env(platforms: str = "cuda,cpu", threads: int | None = None) -> dict:
    """The environment of a worker: ``threads`` threads (default every logical CPU) for fake_spectra's OpenMP, numba's
    parallel loops and BLAS, as many as the CPUs the launcher pins the worker to; JAX on ``platforms`` (the GPU next to
    the CPU, or the CPU only) without preallocating the GPU; the CUDA libraries of the pip wheels on the library path.
    (XLA's own CPU threads follow the process's CPU affinity; SkewerJAX's pass gets ``threads`` from
    ``configure_parallel``, ``sweeps.main``.)"""
    import site

    n = str(int(threads) if threads else os.cpu_count())
    env = dict(
        os.environ,
        OMP_NUM_THREADS=n,
        NUMBA_NUM_THREADS=n,
        OPENBLAS_NUM_THREADS=n,
        MKL_NUM_THREADS=n,
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS=platforms,
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("JAX_COMPILATION_CACHE_DIR", None)  # no persistent compilation cache: every run compiles, as a first call does
    env.pop("XLA_FLAGS", None)
    libs = sorted(str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib"))
    env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])
    return env


def machine_metadata() -> dict:
    """Hardware and software of this process (CPU set, versions, thread environment)."""
    import importlib.metadata as md

    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), platform.processor())
    cores = len({ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("core id")}) or None
    mem = next((int(ln.split()[1]) / 1e6 for ln in open("/proc/meminfo") if ln.startswith("MemTotal")), None)
    vers = {}
    for p in ("jax", "jaxlib", "jax-cuda12-plugin", "numpy", "scipy", "h5py", "fake_spectra", "exojax", "skewerjax"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    gpu = None
    try:
        gpu = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        pass
    env = (
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "XLA_FLAGS",
        "JAX_PLATFORMS",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
    )
    return dict(
        cpu=cpu,
        physical_cores=cores,
        logical_cpus=os.cpu_count(),
        cpu_set=sorted(os.sched_getaffinity(0)),
        ram_GB=mem,
        gpu=gpu,
        python=platform.python_version(),
        versions=vers,
        host=platform.node(),
        env={k: os.environ.get(k) for k in env},
    )


def emit_record(rec: dict) -> None:
    """The worker's last line: the record as JSON (finite floats only: NaN and inf become null)."""
    print(RECORD_PREFIX + json.dumps(_finite(rec), separators=(",", ":")), flush=True)


def _finite(x):
    import numpy as np

    if isinstance(x, float):
        return float(f"{x:.9g}") if np.isfinite(x) else None
    if isinstance(x, (np.floating, np.integer)):
        return _finite(x.item())
    if isinstance(x, np.ndarray):
        return _finite(x.tolist())
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


# --------------------------------------------------------------------------- figures


def fit_slope(x, y) -> float:
    """The slope of log y against log x (least squares), NaN with fewer than two positive points."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = (x > 0) & (y > 0) & np.isfinite(y)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")
