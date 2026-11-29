"""The speed and memory of SkewerJAX's stream mode against fake_spectra (notebooks 3 and 4): one run per (simulation,
skewers per side, setup), each in a fresh process, measured stage by stage, its record stored as JSON
(``scripts/run_scaling.py`` launches them; the notebooks only read the records, ``load_records``).

**The setups** (``SETUPS``), on the skewers along one axis of the box (``AXES``: x, y or z, the run's ``axis``), at the
other two coordinates (i + 1/2) L / n (``modes.nested_grid``; ``skewer_points``), snapshot
25, the lines Lya and Si III 1206 (``LINE_IDS``, ``FS_LINES``), pixels of ``RES_KMS`` = 3 km/s (fake_spectra's ``res``: n_v = int(v_max / res) pixels):

* ``fake_spectra``: its ``Spectra`` with every option at its default (``res`` and the sightlines are its inputs), the
  version of this repository (``external/fake_spectra``), 32 OpenMP threads, ``get_tau("H", 1, 1215)`` then ``get_tau("Si", 3, 1206)``;
* ``skewerjax_cpu``: SkewerJAX's stream route as ``stream.snapshot_optical_depth`` runs it (``stream_cells`` then
  ``tiles_optical_depth``, called apart to time and mark them), every option at its default but three, fake_spectra's
  single-epoch box: ``a_eff`` = the snapshot's a, ``hubble_flow="linear"`` (``aH_ref`` = the snapshot's aH) and
  ``velocity_period`` = n_v dv; its frame's a(s) on n_v + 1 points along the skewer (``frame_spacing`` = L / n_v) and
  the n_v pixels of fake_spectra; ``skewerjax.config.configure_parallel("cpu")`` (the CPU as two JAX devices, both used);
* ``skewerjax_gpu``: the same with ``configure_parallel("gpu")``, the optical depth on the GPU.

**The protocol** (``run``): the snapshot dropped from the page cache before the measured run (``measure.evict_page_cache``,
cold); SkewerJAX first compiles its kernels on the same pixels and options on min(n, 32)^2 TNG50-4 skewers (the
warm-up, timed as ``jit_s``, marked, not part of the measured run). A sampler thread (``measure.ProcessSampler``, every
0.05 s) records the process's anonymous and file-backed memory, the system's available memory, its CPU time, the bytes it
reads from the disk and, for the GPU, the device memory (NVML), with a marker at every stage; a **memory guard** ends the
process (exit ``GUARD_EXIT``) when the system's available memory falls below ``GUARD_GB``, before the machine runs out.

**The stages** are exclusive wall times (``Stages``: entering a stage pauses the enclosing one), as finely as each code
exposes them without changing it:

* fake_spectra: ``setup`` (``Spectra``), ``io`` (every ``get_data`` read), the gas physics by function
  (``physics:density``, ``physics:temperature``, ``physics:neutral_fraction``, ``physics:mass_fraction``,
  ``physics:smoothing_length``, ``physics:velocity``), ``engine`` (its C call ``_Particle_Interpolate``: the search of
  the particles near each sightline and the tau sum together, per file) and ``other`` (the rest of ``get_tau``);
* SkewerJAX: ``setup`` (the reader), ``frame`` (``box_skewers``: a(s)), ``tiling`` (``tile_skewers``), ``pass``
  (``stream_cells``: its own split, by the threads' shares of its wall time, into ``read``, ``reach``, ``read_rest``,
  ``physics:run`` and the rest, plus its set-up and the assembly of the store), ``tiles`` (``tiles_optical_depth``: per
  tile the host's crossings and contributions, overlapped with the device's tau sum, and the device's time).

``summary_stages`` maps both onto the common stages of the figures (``COMMON_STAGES``), ``cpu_stages`` gives the CPU
time of each from the sampler (``CPU_STAGES``). Nothing computed is stored: no skewer, tau or flux, only their sizes.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SETUPS = ("fake_spectra", "skewerjax_cpu", "skewerjax_gpu")
SETUP_NAMES = {"fake_spectra": "fake_spectra", "skewerjax_cpu": "SkewerJAX, CPU", "skewerjax_gpu": "SkewerJAX, GPU"}
SIDES = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)  # sweep 1: n skewers per side, n^2 skewers
SIDES2 = (512, 1024)  # sweep 2: the n at which the three simulations are run (where sweep 1 ran every setup)
SIMULATIONS = ("TNG50-4", "TNG50-3", "TNG50-2")  # sweep 2, from the coarsest
SWEEP1_SIM = "TNG50-2"
SNAP = 25
AXES = {"x": 1, "y": 2, "z": 3}  # the axis of the skewers: every configuration is run along each, its runs averaged
AXIS = 2  # along y: the axis of the first runs, the default
RES_KMS = 3.0  # fake_spectra's res: the pixels of every run
FS_LINES = (("H", 1, 1215), ("Si", 3, 1206))  # Lya, Si III 1206: fake_spectra's get_tau, in this order
LINE_IDS = ("HI-LyA", "SiIII-1206")  # the same lines in SkewerJAX (``LineBundle``, Lya the reference line)
TILE_SIZE = 1024  # SkewerJAX's default (stream.snapshot_optical_depth)
WARMUP_SIM, WARMUP_SIDE = "TNG50-4", 32
GUARD_GB = float(os.environ.get("SKEWERJAX_FS_GUARD_GB", "3.0"))  # the memory guard: the run ends below this available memory
GUARD_EXIT = 77
GUARD_PREFIX = "SKEWERJAX_FS_MEMORY_GUARD "
COMMON_STAGES = ("setup", "io", "selection", "physics", "store", "crossings", "engine", "output")
"""The stages of the time figures (``summary_stages``), in the order of the pipelines (SkewerJAX-core notebook 07):

* ``setup``: fake_spectra's ``Spectra``; SkewerJAX's reader, frame, tiling and the set-up of its pass;
* ``io``: the snapshot's reads;
* ``selection``: SkewerJAX's reach test and the assignment of the cells to tiles (fake_spectra's search of the particles
  near each sightline is inside its engine);
* ``physics``: the gas physics;
* ``store``: SkewerJAX's store assembly, the compact store of the cells within reach and every tile's list of cells,
  from the blocks of the pass (core notebook 07, stage 5);
* ``crossings``: SkewerJAX's crossings of the skewers with the Voronoi cells and their contributions (stages 6 and 7),
  where the device waited for them (the rest runs while the device sums the previous tiles);
* ``engine``: the tau sum (fake_spectra's C call, its search included; SkewerJAX's engine call on its JAX device, the
  writing of each tile into the output included);
* ``output``: fake_spectra's Python around its calls (``other``, the rest of ``get_tau``): adding each file's tau into
  the output, an array of N_skewers x n_v float64, once per file and line, and for Si III the ion fraction from its
  Cloudy table (``_get_elem_den``) with the selection of the particles that carry the element, which are not timed apart.

``DEVICE_STAGES`` run on SkewerJAX's JAX device (the CPU itself in ``skewerjax_cpu``, the GPU in ``skewerjax_gpu``);
every other stage runs on the host's CPU, in both codes."""
DEVICE_STAGES = ("engine",)
CPU_STAGES = ("setup", "io", "selection", "physics", "store", "tiles", "engine", "output")
"""The stages of the CPU-time figures (``cpu_stages``): those of ``COMMON_STAGES`` that the sampler's markers separate,
with SkewerJAX's ``crossings`` and ``engine``, which overlap in time, as one: ``tiles``."""


def on_gpu(setup: str, stage: str) -> bool:
    """Whether ``stage`` of ``setup`` ran on the GPU (``DEVICE_STAGES`` of ``skewerjax_gpu``)."""
    return setup == "skewerjax_gpu" and stage in DEVICE_STAGES


def run_id(sim: str, n: int, setup: str, axis: str = "y") -> str:
    """The id of a run, and the name of its record file: e.g. ``TNG50-2_n0256_y_skewerjax_gpu``."""
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}, got {setup!r}.")
    if axis not in AXES:
        raise ValueError(f"axis must be one of {tuple(AXES)}, got {axis!r}.")
    return f"{sim}_n{int(n):04d}_{axis}_{setup}"


def run_config(sim: str, n: int, setup: str, axis: str = "y", sweeps=()) -> dict:
    """The configuration of one run."""
    return dict(
        id=run_id(sim, n, setup, axis),
        sim=sim,
        snap=SNAP,
        n=int(n),
        n_skewers=int(n) ** 2,
        setup=setup,
        axis=axis,
        res_kms=RES_KMS,
        lines=list(LINE_IDS),
        tile_size=TILE_SIZE,
        sweeps=list(sweeps),
    )


def skewer_points(n: int, box: float, axis: str = "y") -> np.ndarray:
    """(n^2, 3) [cMpc]: a point of each skewer along ``axis``, its coordinate along the axis 0 and the other two
    (i + 1/2) box / n (``modes.nested_grid``, in the order of the axes)."""
    from skewerjax.simulations.modes import nested_grid

    U, V = nested_grid(int(n), box)
    cofm = np.zeros((U.size, 3))
    cofm[:, [k for k in range(3) if k != AXES[axis] - 1]] = np.column_stack([U, V])
    return cofm


# --------------------------------------------------------------------------- the exclusive stage timer
class Stages:
    """Exclusive wall time and calls per stage (any names): entering a stage pauses the enclosing one; each change of
    stage is marked on ``marker`` (a sampler's), the enclosing stage marked again on the way out."""

    def __init__(self, marker=None):
        self.t, self.calls = defaultdict(float), defaultdict(int)
        self._stack = []
        self.marker = marker

    @contextlib.contextmanager
    def stage(self, name: str):
        now = time.perf_counter()
        if self._stack:
            self.t[self._stack[-1][0]] += now - self._stack[-1][1]
        self._stack.append([name, now])
        self.calls[name] += 1
        if self.marker is not None:
            self.marker(name)
        try:
            yield
        finally:
            name, t0 = self._stack.pop()
            now = time.perf_counter()
            self.t[name] += now - t0
            if self._stack:
                self._stack[-1][1] = now
                if self.marker is not None:
                    self.marker(self._stack[-1][0])

    @contextlib.contextmanager
    def patched(self, *targets):
        """Every call of ``obj.attr`` timed as stage ``name``, for each ``(obj, attr, name)``, restored on exit."""
        saved = []
        for obj, attr, name in targets:
            f, own = getattr(obj, attr), attr in vars(obj)

            def timed(*a, _f=f, _name=name, **k):
                with self.stage(_name):
                    return _f(*a, **k)

            saved.append((obj, attr, f, own))
            setattr(obj, attr, timed)
        try:
            yield self
        finally:
            for obj, attr, f, own in reversed(saved):
                setattr(obj, attr, f) if own else delattr(obj, attr)


# --------------------------------------------------------------------------- the sampler with its guard
def guarded_sampler(gpu: bool = False, jax_gpu=None, guard_GB: float = GUARD_GB):
    """A ``measure.ProcessSampler`` that also ends the process (exit ``GUARD_EXIT``, a line ``GUARD_PREFIX`` + JSON on
    stderr: the stage, the memory) when the system's available memory falls below ``guard_GB``."""
    from skewerjax_fs.measure import ProcessSampler, mem_available, read_status

    class Guarded(ProcessSampler):
        def _sample(self):
            super()._sample()
            avail = mem_available() / 1e9
            if 0 <= avail < guard_GB:
                st = read_status()
                info = dict(
                    stage=self.markers[-1][1] if self.markers else None,
                    t=self.now(),
                    avail_GB=avail,
                    anon_GB=st.get("RssAnon", 0) / 1e9,
                    file_GB=st.get("RssFile", 0) / 1e9,
                    guard_GB=guard_GB,
                )
                sys.stderr.write(GUARD_PREFIX + json.dumps(info) + "\n")
                sys.stderr.flush()
                os._exit(GUARD_EXIT)

    return Guarded(gpu=gpu, jax_gpu=jax_gpu)


# --------------------------------------------------------------------------- the two codes
def run_fake_spectra(c: dict, snap_base, H, T: Stages) -> dict:
    """fake_spectra on the skewers (module docstring): its facts and the C engine's calls (particles, seconds)."""
    from fake_spectra.spectra import Spectra

    cofm = skewer_points(int(c["n"]), H.box_cMpc, c.get("axis", "y")) / H.code_length_cMpc  # [ckpc/h]
    axis = np.full(len(cofm), AXES[c.get("axis", "y")], dtype=np.int32)
    calls = []
    with tempfile.TemporaryDirectory(prefix="fs_sweeps_") as work, contextlib.redirect_stdout(io.StringIO()):
        with T.stage("setup"):
            fs = Spectra(
                SNAP, str(snap_base), cofm, axis, res=c["res_kms"], savefile="t.hdf5", savedir=work, reload_file=True, quiet=True
            )
        engine = fs._do_interpolation_work

        def counted(pos, *a, **k):  # the particles handed to the C engine, file by file
            t0 = time.perf_counter()
            out = engine(pos, *a, **k)
            calls.append((int(np.shape(pos)[0]), time.perf_counter() - t0))
            return out

        fs._do_interpolation_work = counted
        snap, gas = fs.snapshot_set, fs.gasprop
        targets = [
            (snap, "get_data", "io"),
            (snap, "get_smooth_length", "physics:smoothing_length"),
            (snap, "get_peculiar_velocity", "physics:velocity"),
            (gas, "get_code_rhoH", "physics:density"),
            (gas, "get_temp", "physics:temperature"),
            (gas, "get_reproc_HI", "physics:neutral_fraction"),
            (fs, "get_mass_frac", "physics:mass_fraction"),
            (fs, "_do_interpolation_work", "engine"),
        ]
        if getattr(gas, "absnap", snap) is not snap:  # its reads through another object: timed as I/O too
            targets.append((gas.absnap, "get_data", "io"))
        try:
            with T.patched(*targets), T.stage("other"):
                taus = [np.asarray(fs.get_tau(*line)) for line in FS_LINES]
        finally:
            fs._do_interpolation_work = engine
    return dict(
        nbins=int(fs.nbins),
        dvbin=float(fs.dvbin),
        vmax=float(fs.vmax),
        kernel=int(fs.kernel_int),
        tautail=float(fs.tautail),
        n_files=int(fs.snapshot_set.get_n_segments()),
        tau_bytes=int(sum(t.nbytes for t in taus)),
        tau_shape=[len(taus), *taus[0].shape],
        engine_calls=dict(particles=[p for p, _ in calls], seconds=[round(s, 4) for _, s in calls]),
    )


def _skewerjax_calls(reader, n: int, devices, T: Stages, marker=None, axis: str = "y") -> tuple:
    """SkewerJAX's stream route on n^2 skewers (module docstring), timed in ``T``: (pass info, tiles info, facts)."""
    from skewerjax.core import LineBundle
    from skewerjax.simulations import stream as st

    H = reader.header
    L = H.box_cMpc
    nbins, dv = H.pixel_grid(RES_KMS)
    v = (np.arange(nbins) + 0.5) * dv
    lines = LineBundle(list(LINE_IDS), ref_line_id=LINE_IDS[0])
    cofm = skewer_points(n, L, axis)
    with T.stage("frame"):
        paths, frame = st.box_skewers(cofm, AXES[axis], L, H.cosmology(), H.a, frame_spacing=L / nbins)
    with T.stage("tiling"):
        tile_of = st.tile_skewers(paths, TILE_SIZE)
    with T.stage("pass"):
        store, pinfo = st.stream_cells(reader, paths, tile_of, list(lines.species_keys), {"run": {}}, marker=marker)
    with T.stage("tiles"):
        taus, tinfo = st.tiles_optical_depth(
            store,
            "run",
            paths,
            tile_of,
            frame,
            v,
            lines,
            velocity_period=nbins * dv,
            a_eff=float(H.a),
            hubble_flow="linear",
            aH_ref=float(H.velfac_kms_per_cMpc),
            engines={"tau": list(devices)},
        )
    facts = dict(
        nbins=int(nbins),
        dvbin=float(dv),
        frame_points=int(np.shape(frame.s_grid)[1]),
        n_tiles=int(tile_of.max()) + 1,
        tau_bytes=int(taus["tau"].nbytes),
        tau_shape=list(taus["tau"].shape),
        tau_dtype=str(taus["tau"].dtype),
        store_bytes=int(store.nbytes),
    )
    del taus, store
    return pinfo, tinfo, facts


def _pass_record(pinfo: dict) -> dict:
    """The pass's info without its per-block lists, which are summed (and kept as short per-block arrays)."""
    from skewerjax.simulations import stream as st

    p = {k: v for k, v in pinfo.items() if k != "blocks"}
    blocks = pinfo.get("blocks") or []
    p["blocks_total"] = dict(
        rows=int(sum(b["rows"] for b in blocks)),
        needed=int(sum(b["needed"] for b in blocks)),
        pairs=int(sum(b["pairs"] for b in blocks)),
        tests=float(sum(b["tests"] for b in blocks)),
        read_bytes=int(sum(x[3] for b in blocks for x in b["read"].values())),
        read_bytes_geometry=int(sum(x[3] for b in blocks for k, x in b["read"].items() if k in st.GEOMETRY)),
    )
    p["blocks_per_block"] = dict(
        rows=[b["rows"] for b in blocks], needed=[b["needed"] for b in blocks], file=[b.get("file") for b in blocks]
    )
    return p


def _tiles_record(tinfo: dict, t_offset: float) -> dict:
    """Per tile: its sizes, the host's times (crossings, contributions, the wait not hidden) and the device's, on the
    sampler's clock; and their sums."""
    rows = tinfo["rows"]
    per = [
        dict(
            n_skewers=r["n_skewers"],
            n_cells=r["n_cells"],
            n_pieces=r["n_pieces"],
            n_contributions=r["n_contributions"],
            contributions_bytes=r["contributions_bytes"],
            geometry_s=r["geometry_s"],
            contributions_s=r["contributions_s"],
            wait_s=r["wait_s"],
            tau_s=r["tau_s"]["tau"],
            prep_start=r["prep_start"] + t_offset,
            prep_end=r["prep_end"] + t_offset,
            tau_start=r["tau_start"]["tau"] + t_offset,
            tau_end=r["tau_end"]["tau"] + t_offset,
            engine=(r.get("engine") or {}).get("tau"),
        )
        for r in rows
    ]
    tot = {k: float(sum(x[k] for x in per)) for k in ("geometry_s", "contributions_s", "wait_s", "tau_s")}
    tot.update(
        n_pieces=int(sum(x["n_pieces"] for x in per)),
        n_contributions=int(sum(sum(x["n_contributions"]) for x in per)),
        max_contributions_bytes=int(max((x["contributions_bytes"] for x in per), default=0)),
    )
    return dict(n_tiles=tinfo["n_tiles"], total=tot, per_tile=per)


# --------------------------------------------------------------------------- one run
def run(c: dict, data_dir) -> dict:
    """Measure the run ``c`` (``run_config``) in this process (module docstring); returns its record."""
    from skewerjax import config
    from skewerjax.simulations import ArepoHDF5Reader

    from skewerjax_fs.measure import cache_state, evict_page_cache, machine_metadata, stage_peaks
    from skewerjax_fs.versions import code_versions

    setup = c["setup"]
    gpu = []
    if setup != "fake_spectra":
        import jax

        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        gpu = config.devices("gpu")
        if setup == "skewerjax_gpu" and not gpu:
            raise RuntimeError("skewerjax_gpu needs a GPU (configure_parallel('gpu')).")
    devices = gpu if setup == "skewerjax_gpu" else config.devices("cpu") if setup == "skewerjax_cpu" else []
    sampler = guarded_sampler(gpu=setup == "skewerjax_gpu", jax_gpu=gpu)
    sampler.mark("start")
    rec = dict(
        id=c["id"],
        config=c,
        status="ok",
        date=time.strftime("%Y-%m-%d %H:%M"),
        machine=machine_metadata(),
        versions=code_versions(),
        parallel=config.parallel_info(),
        precision=config.get_precision(),
        devices=[str(d) for d in devices],
        device_kinds=[getattr(d, "device_kind", None) for d in devices],
        omp_threads=os.environ.get("OMP_NUM_THREADS"),
    )
    snap_base = Path(data_dir) / c["sim"]
    if setup != "fake_spectra":  # the warm-up: the same kernels, on TNG50-4 (not the measured run)
        sampler.mark("warm-up")
        t0 = time.perf_counter()
        warm = ArepoHDF5Reader(Path(data_dir) / WARMUP_SIM, SNAP)
        _skewerjax_calls(warm, min(int(c["n"]), WARMUP_SIDE), devices, Stages(), axis=c.get("axis", "y"))
        rec["jit_s"] = time.perf_counter() - t0
        del warm
    reader = ArepoHDF5Reader(snap_base, SNAP)
    snapdir = Path(reader.files[0]).parent
    evict_page_cache(snapdir)
    rec["cache_fraction"] = cache_state(snapdir)
    T = Stages(marker=sampler.mark)
    t_run = time.perf_counter()
    t_mark = sampler.now()
    if setup == "fake_spectra":  # SkewerJAX's reader only gives the header (the skewers' positions): not timed
        H = reader.header
    else:
        with T.stage("setup"):
            reader = ArepoHDF5Reader(snap_base, SNAP)
            H = reader.header
    rec["snapshot"] = dict(
        n_gas=int(H.n_gas),
        box_cMpc=float(H.box_cMpc),
        n_files=int(H.n_files),
        redshift=float(H.redshift),
        a=float(H.a),
        velfac=float(H.velfac_kms_per_cMpc),
    )
    if setup == "fake_spectra":
        rec["fake_spectra"] = run_fake_spectra(c, snap_base, H, T)
    else:
        pinfo, tinfo, facts = _skewerjax_calls(reader, int(c["n"]), devices, T, marker=sampler.mark, axis=c.get("axis", "y"))
        rec["pass"] = _pass_record(pinfo)
        rec["tiles"] = _tiles_record(tinfo, tinfo["t0"] - sampler.t0)
        rec["skewerjax"] = facts
    sampler.mark("done")
    rec["wall_s"] = time.perf_counter() - t_run
    rec["stages_s"] = dict(T.t)
    rec["stage_calls"] = dict(T.calls)
    rec["stages"] = summary_stages(rec)
    tl = sampler.stop()
    rec["timeline"] = tl
    rec["markers"] = [[round(t, 4), name] for t, name in sampler.markers]
    rec["jax_gpu"] = sampler.jax_stats
    run_marks = [(t, name) for t, name in sampler.markers if t >= t_mark - 1e-9]
    rec["stage_memory"] = stage_peaks(tl, run_marks)
    t = np.asarray(tl["t"], dtype=float)
    sel = t >= t_mark
    peak = lambda key, f=np.nanmax: (lambda x: None if not np.any(np.isfinite(x)) else float(f(x)))(
        np.asarray(tl[key], float)[sel]
    )  # noqa: E731
    rss = np.asarray(tl["anon_GB"], float) + np.asarray(tl["file_GB"], float) + np.asarray(tl["shmem_GB"], float)
    rec["peak"] = dict(
        anon_GB=peak("anon_GB"),
        file_GB=peak("file_GB"),
        rss_GB=float(np.nanmax(rss[sel])),
        gpu_GB=peak("gpu_GB"),
        min_avail_GB=peak("avail_GB", np.nanmin),
        hwm_GB=peak("hwm_GB"),
    )
    rec["baseline"] = dict(
        anon_GB=float(np.asarray(tl["anon_GB"], float)[sel][0]), gpu_GB=float(np.asarray(tl["gpu_GB"], float)[sel][0])
    )
    rd, cpu = np.asarray(tl["read_GB"], float), np.asarray(tl["cpu_s"], float)
    rec["read_GB"] = float(rd[-1] - rd[sel][0])
    rec["cpu_s"] = float(cpu[-1] - cpu[sel][0])
    return rec


# --------------------------------------------------------------------------- the stages of the figures
def summary_stages(rec: dict) -> dict:
    """{stage of ``COMMON_STAGES``: s} of a record: its exclusive stages mapped onto the common ones (module docstring);
    SkewerJAX's pass split by its threads' shares of its wall time, its tiles into the device's tau time and the host's
    exposed rest."""
    s = rec["stages_s"]
    out = dict.fromkeys(COMMON_STAGES, 0.0)
    if rec["config"]["setup"] == "fake_spectra":
        out["setup"] = s.get("setup", 0.0)
        out["io"] = s.get("io", 0.0)
        out["physics"] = sum(v for k, v in s.items() if k.startswith("physics:"))
        out["engine"] = s.get("engine", 0.0)
        out["output"] = s.get("other", 0.0)
        return out
    p, tl = rec["pass"], rec["tiles"]["total"]
    tm = p.get("timings", {})
    out["setup"] = s.get("setup", 0.0) + s.get("frame", 0.0) + s.get("tiling", 0.0) + p.get("setup_s", 0.0)
    out["io"] = tm.get("read", 0.0) + tm.get("read_rest", 0.0)
    out["physics"] = sum(v for k, v in tm.items() if k.startswith("physics:"))
    out["selection"] = sum(v for k, v in tm.items() if k not in ("read", "read_rest") and not k.startswith("physics:"))
    out["store"] = max(s.get("pass", 0.0) - p.get("setup_s", 0.0) - p.get("pass_s", 0.0), 0.0)  # the assembly of the store
    out["engine"] = tl["tau_s"]
    out["crossings"] = max(
        s.get("tiles", 0.0) - tl["tau_s"], 0.0
    )  # the host's crossings and contributions not hidden behind the device
    return out


_CPU_STAGE_OF = {
    "setup": "setup",
    "frame": "setup",
    "tiling": "setup",
    "io": "io",
    "engine": "engine",
    "other": "output",
    "assemble": "store",
    "tiles": "tiles",
}


def cpu_stages(rec: dict) -> dict:
    """{stage of ``CPU_STAGES``: CPU seconds} of a record: the process's CPU time (user + system, summed over its
    threads; the sampler's, every 0.05 s) between its stage markers. fake_spectra: every stage marked. SkewerJAX: the
    pass's CPU time split among I/O, selection and gas physics by its threads' shares of the pass (as its wall time);
    the store assembly; the tiles, the host's crossings and contributions and the tau sum together (on the CPU they
    overlap; on the GPU the tau sum is not CPU time, and ``tiles`` is the host's part only). For a mean of runs
    (``aggregate``), the mean of theirs."""
    if "derived" in rec:
        return rec["derived"]["cpu"]
    tl, marks = rec["timeline"], rec["markers"]
    t, cpu = np.asarray(tl["t"], float), np.asarray(tl["cpu_s"], float)
    ok = np.isfinite(cpu)
    t, cpu = t[ok], cpu[ok]
    ends = [m[0] for m in marks[1:]] + [t[-1]]
    raw = defaultdict(float)
    for (t0, name), t1 in zip(marks, ends):
        raw["physics" if name.startswith("physics:") else name] += float(np.interp(t1, t, cpu) - np.interp(t0, t, cpu))
    out = dict.fromkeys(CPU_STAGES, 0.0)
    for name, v in raw.items():
        st = "physics" if name == "physics" else _CPU_STAGE_OF.get(name)
        if st is not None:
            out[st] += v
    if rec["config"]["setup"] != "fake_spectra":
        ts = rec["pass"].get("thread_seconds", {})
        tot = sum(ts.values())
        share = lambda keys: sum(v for k, v in ts.items() if keys(k)) / tot if tot > 0 else 0.0  # noqa: E731
        cp = raw.get("pass", 0.0)
        out["io"] = cp * share(lambda k: k in ("read", "read_rest"))
        out["physics"] = cp * share(lambda k: k.startswith("physics:"))
        out["selection"] = cp * share(lambda k: k not in ("read", "read_rest") and not k.startswith("physics:"))
    return out


def gpu_seconds(rec: dict) -> float | None:
    """The time the GPU spent on the tau sum (its engine calls), None for a setup without a GPU."""
    return float(rec["tiles"]["total"]["tau_s"]) if rec["config"]["setup"] == "skewerjax_gpu" else None


# --------------------------------------------------------------------------- the records
def load_records(folder) -> dict:
    """{id: record} of every record file (``<id>.json``) in ``folder``, the common stages of each run recomputed from its
    measured ones (``summary_stages``)."""
    out = {}
    for p in sorted(Path(folder).glob("*.json")):
        with open(p) as f:
            r = json.load(f)
        if r.get("status") == "ok" and "stages_s" in r:
            r["stages"] = summary_stages(r)  # from the measured stages, in this version's common stages
        out[r["id"]] = r
    return out


def _ran(records: dict, sim: str, n: int, setup: str) -> bool:
    """Whether ``setup`` ran (status ok) at (sim, n) along at least one axis."""
    return any(records.get(run_id(sim, n, setup, ax), {}).get("status") == "ok" for ax in AXES)


def sweep1_sides_ok(records: dict, sim: str = SWEEP1_SIM, sides=SIDES) -> list:
    """The n of sweep 1 at which every setup ran (status ok along at least one axis)."""
    return [n for n in sides if all(_ran(records, sim, n, s) for s in SETUPS)]


def sweep2_side(records: dict, sides=SIDES2) -> int | None:
    """The n of sweep 2 that the notebooks show: the largest of ``sides`` at which every setup ran in every simulation,
    or None."""
    ok = [n for n in sides if all(_ran(records, sim, n, s) for sim in SIMULATIONS for s in SETUPS)]
    return max(ok) if ok else None


MEMORY_STAGES = ("setup", "read", "assembly", "engine", "other")
"""The stages of the memory figures (``stage_memory``): what the sampler's markers separate in both codes. Set-up;
reading the snapshot with its gas physics (fake_spectra's reads and physics, file by file; SkewerJAX's pass, whose
threads read, test and compute at once); the assembly of SkewerJAX's store; the engine (fake_spectra's C calls;
SkewerJAX's tiles: crossings, contributions and the tau sum); other (the rest)."""
_MEMORY_STAGE_OF = {
    "setup": "setup",
    "frame": "setup",
    "tiling": "setup",
    "pass": "read",
    "assemble": "assembly",
    "tiles": "engine",
    "io": "read",
    "engine": "engine",
    "other": "other",
}


def memory_stage(marker: str) -> str | None:
    """The stage of ``MEMORY_STAGES`` of a marker (fake_spectra's gas physics counts as reading: it runs file by file
    between the reads), None for the markers outside the measured run."""
    if marker.startswith("physics:"):
        return "read"
    return _MEMORY_STAGE_OF.get(marker)


def stage_memory(rec: dict) -> dict:
    """{stage of ``MEMORY_STAGES``: dict(anon_GB, file_GB, gpu_GB: the peaks within it; duration_s)} of a record; for a
    mean of runs (``aggregate``), the mean of theirs."""
    if "derived" in rec:
        return rec["derived"]["memory"]
    out = {}
    for name, v in rec["stage_memory"].items():
        st = memory_stage(name)
        if st is None:
            continue
        cur = out.setdefault(st, dict(anon_GB=np.nan, file_GB=np.nan, gpu_GB=np.nan, duration_s=0.0))
        for k in ("anon_GB", "file_GB", "gpu_GB"):
            x = v.get(k)
            if x is not None and np.isfinite(x):
                cur[k] = x if not np.isfinite(cur[k]) else max(cur[k], x)
        cur["duration_s"] += float(v.get("duration_s", 0.0))
    return out


def fine_stages(rec: dict) -> dict:
    """{stage: s} of a record, as finely as its code is measured (module docstring). fake_spectra: its exclusive stages.
    SkewerJAX: the reader, the frame, the tiling; the pass's set-up, its stages (the threads' shares of its wall time:
    the geometry read, the reach test, the cells to tiles, the read of the other datasets, the gas physics); the
    assembly of the store; the tiles' host time not hidden behind the device (the crossings and contributions) and the
    device time (the tau sum). For a mean of runs (``aggregate``), the mean of theirs."""
    if "derived" in rec:
        return rec["derived"]["fine"]
    s = rec["stages_s"]
    if rec["config"]["setup"] == "fake_spectra":
        return dict(s)
    p, tl = rec["pass"], rec["tiles"]["total"]
    tm = p.get("timings", {})
    names = {
        "read": "pass: geometry read",
        "reach": "pass: reach test",
        "tiles": "pass: cells to tiles",
        "read_rest": "pass: rest read",
    }
    out = {
        "reader": s.get("setup", 0.0),
        "frame": s.get("frame", 0.0),
        "tiling": s.get("tiling", 0.0),
        "pass: set-up": p.get("setup_s", 0.0),
    }
    for k, v in tm.items():
        out["pass: gas physics" if k.startswith("physics:") else names.get(k, f"pass: {k}")] = v
    out["store assembly"] = max(s.get("pass", 0.0) - p.get("setup_s", 0.0) - p.get("pass_s", 0.0), 0.0)
    out["tiles: crossings and contributions (exposed)"] = max(s.get("tiles", 0.0) - tl["tau_s"], 0.0)
    out["tiles: tau sum (device)"] = tl["tau_s"]
    return out


def _mean_tree(vals: list):
    """The mean of values of the same structure: dicts key by key (the keys of the first), numbers averaged over the
    finite ones (None when all are None, NaN when none is finite), equal values kept as they are; anything else (lists:
    timelines, markers, per-tile rows; strings) from the first."""
    v0 = vals[0]
    if isinstance(v0, dict):
        return {k: _mean_tree([v[k] for v in vals if isinstance(v, dict) and k in v]) for k in v0}
    if isinstance(v0, (str, bool, list, tuple)) or all(v == v0 for v in vals):
        return v0
    if all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in vals):
        x = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(x)) if x else (None if all(v is None for v in vals) else float("nan"))
    return v0


def aggregate(runs: list) -> dict:
    """The mean of the runs of one configuration along different axes (status ok), as one record: every number the mean
    of the runs' (``_mean_tree``), their CPU-time, memory and fine stages computed first and averaged (``derived``, which
    ``cpu_stages``, ``stage_memory`` and ``fine_stages`` then return); lists (the timelines) from the run along y, or the
    first. Plus ``runs`` {axis: record}, ``n_runs`` and ``spread``: (min, max) over the runs of the total wall time
    (``wall``), the CPU time (``cpu_s``) and the peak anonymous memory (``anon_GB``)."""
    runs = sorted(runs, key=lambda r: "yxz".index(r["config"].get("axis", "y")))
    for r in runs:
        if "derived" not in r:
            r["derived"] = dict(cpu=cpu_stages(r), memory=stage_memory(r), fine=fine_stages(r))
    out = _mean_tree(runs)
    rng = lambda f: (float(min(f(r) for r in runs)), float(max(f(r) for r in runs)))  # noqa: E731
    out.update(
        runs={r["config"].get("axis", "y"): r for r in runs},
        n_runs=len(runs),
        spread=dict(
            wall=rng(lambda r: sum(r["stages"].values())),
            cpu_s=rng(lambda r: r["cpu_s"]),
            anon_GB=rng(lambda r: r["peak"]["anon_GB"]),
        ),
    )
    return out


def sweep_table(records: dict, sweep: int, n2: int | None = None) -> list:
    """The configurations of a sweep, in the order of its parameter: [dict(x, label, sim, n, records {setup: the mean of
    its runs along the axes with status ok (``aggregate``)}, missing {setup: status, when no run is ok}, failed {setup:
    {axis: status} of its runs that are not ok})]. Sweep 1: n of ``SWEEP1_SIM``; sweep 2: the simulations at ``n2``
    (default ``sweep2_side``), by their cells."""
    if sweep == 1:
        keys = [(SWEEP1_SIM, n) for n in SIDES]
    else:
        n2 = n2 or sweep2_side(records)
        if n2 is None:
            return []
        keys = [(sim, n2) for sim in SIMULATIONS]
    rows = []
    for sim, n in keys:
        recs, miss, failed = {}, {}, {}
        for s in SETUPS:
            got = {ax: records[run_id(sim, n, s, ax)] for ax in AXES if run_id(sim, n, s, ax) in records}
            ok = [r for r in got.values() if r.get("status") == "ok"]
            bad = {ax: r.get("status") for ax, r in got.items() if r.get("status") != "ok"}
            if ok:
                recs[s] = aggregate(ok)
            else:
                miss[s] = next(iter(bad.values()), "pending")
            if bad:
                failed[s] = bad
        if not recs and all(v == "pending" for v in miss.values()):
            continue
        n_gas = next((r["snapshot"]["n_gas"] for r in recs.values()), None)
        x = n * n if sweep == 1 else n_gas
        label = f"{n} x {n} = {n * n:,} skewers" if sweep == 1 else f"{sim}: {n_gas:,} cells" if n_gas else sim
        rows.append(dict(x=x, label=label, sim=sim, n=n, records=recs, missing=miss, failed=failed))
    return sorted(rows, key=lambda r: (r["x"] is None, r["x"] or 0))


def main(argv=None):  # the worker: one run in its own process, its record as JSON on the last line of its output
    import argparse

    ap = argparse.ArgumentParser(description="One run of the scaling sweeps (a worker).")
    ap.add_argument("config", help="the configuration, JSON (run_config)")
    ap.add_argument("--data", required=True, help="the folder of the simulations ($SKEWERJAX_DATA)")
    a = ap.parse_args(argv)
    c = json.loads(a.config)
    from skewerjax import config

    config.configure_parallel("gpu" if c["setup"] == "skewerjax_gpu" else "cpu")  # before anything imports JAX
    from skewerjax_fs.measure import emit_record

    emit_record(run(c, a.data))


if __name__ == "__main__":
    main()
