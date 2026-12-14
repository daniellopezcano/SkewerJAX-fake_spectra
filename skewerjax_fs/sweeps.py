"""The speed and memory of SkewerJAX's stream mode against fake_spectra (notebooks 4 and 5): one run per configuration
(simulation, skewers per side, axis, line set, CPU set, setup), each in a fresh process, measured stage by stage, its
record stored as JSON. ``skewerjax_fs.campaign`` says which configurations make the campaign and ``scripts/run_scaling.py``
launches them (pinned to their CPUs, watched for interference); this module is the **worker** (``run``, ``main``) and
the reading of its records (``load_records``, ``aggregate``, the stages of the figures).

**The setups** (``SETUPS``), on n^2 skewers along one axis of the box (``AXES``: x, y or z, the run's ``axis``), at
the other two coordinates (i + 1/2) L / n (``modes.nested_grid``; ``skewer_points``), snapshot 25, the lines of the
run's line set (``LINE_SETS``: Lyα only, or Lyα and Si III 1206), pixels of ``RES_KMS`` = 3 km/s (fake_spectra's
``res``: n_v = int(v_max / res) pixels):

* ``fake_spectra``: its ``Spectra`` with every option at its default (``res`` and the sightlines are its inputs), the
  version ``versions.FS_VERSION`` (``$SKEWERJAX_FS_VERSION``, default ``bee01c8``: its build in ``external/builds/``;
  the record says which, ``versions.fake_spectra``), one OpenMP thread per CPU of the run's set, ``get_tau`` once
  per line. The sightlines are handed to it **shuffled** (``order="shuffled"``, a fixed seed): its C engine gives each
  OpenMP thread a contiguous block of the list (a static schedule), and TNG stores its outer fuzz (88 % of the gas of
  TNG50-2) in files that are slabs of the box across x, so with the skewers in the lattice's order a few threads did
  most of each file's work along y and z. Shuffled, every thread gets skewers from the whole box. fake_spectra computes
  every sightline alone, so the order changes nothing in its tau (bit for bit, checked on 64 TNG50-4 skewers); the
  output stays in the shuffled order (the permutation is known), and is put back in the lattice's order only to be
  saved, after the measurement. ``order="lattice"`` hands them over in the lattice's order (the runs of 2026-11);
* ``skewerjax_cpu``: SkewerJAX's stream route as ``stream.snapshot_optical_depth`` runs it (``stream_cells`` then
  ``tiles_optical_depth``, called apart to time and mark them), every option at its default but three, fake_spectra's
  single-epoch box: ``a_eff`` = the snapshot's a, ``hubble_flow="linear"`` (``aH_ref`` = the snapshot's aH) and
  ``velocity_period`` = n_v dv; its frame's a(s) on n_v + 1 points along the skewer (``frame_spacing`` = L / n_v) and
  the n_v pixels of fake_spectra; ``skewerjax.config.configure_parallel("cpu", threads=<the CPUs of the run's set>)``
  (the CPU as two JAX devices, both used);
* ``skewerjax_gpu``: the same with ``configure_parallel("gpu", ...)``, the optical depth on the GPU.

**The protocol** (``run``): the launcher pins the process to the CPUs of its set (``taskset``) and gives every thread
pool that many threads (OpenMP, numba, the pass); the snapshot is dropped from the page cache before the measured run
(``measure.evict_page_cache``, cold). There is **no warm-up**: SkewerJAX compiles its kernels inside the measured run,
as a user's first call does, and the time spent compiling is recorded (``CompileClock``: JAX's tracing, lowering and
backend compilation, numba's compilation; summed over the threads, so it can overlap other work). A sampler thread
(``measure.ProcessSampler``, every 0.05 s) records the process's anonymous and file-backed memory, the system's
available memory, its CPU time, the bytes it reads from the disk and, for the GPU, the device memory (NVML), with a
marker at every stage; a **memory guard** ends the process (exit ``GUARD_EXIT``) when the system's available memory
falls below ``GUARD_GB``, before the machine runs out. Every marker and the progress of the engine are printed
(``MARK_PREFIX``, ``PROGRESS_PREFIX``) for the launcher, which shows them (``run_scaling.py status``).

**The stages** are exclusive wall times (``Stages``: entering a stage pauses the enclosing one), as finely as each code
exposes them without changing it:

* fake_spectra: ``setup`` (``Spectra``), ``io`` (every ``get_data`` read), ``physics`` (its gas physics: the density,
  temperature, neutral fraction, mass fraction, smoothing length and velocity functions), ``engine`` (its C call
  ``_Particle_Interpolate``: the search of the particles near each sightline and the tau sum together, per file) and
  ``other`` (the rest of ``get_tau``);
* SkewerJAX: ``setup`` (the reader), ``frame`` (``box_skewers``: a(s)), ``tiling`` (``tile_skewers``), ``pass``
  (``stream_cells``: its own split, by the threads' shares of its wall time, into ``read``, ``reach``, ``read_rest``,
  ``physics:run`` and the rest, plus its set-up and the assembly of the store), ``tiles`` (``tiles_optical_depth``: per
  tile the host's crossings and contributions, overlapped with the device's tau sum, and the device's time).

``summary_stages`` maps both onto the common stages of the figures (``COMMON_STAGES``), ``cpu_stages`` gives the CPU
time of each from the sampler (``CPU_STAGES``). Nothing computed is kept, unless the configuration asks for it
(``save_tau``: the tau of every skewer, in the lattice's order, written to ``save_dir`` after the measured run, outside
it, and flushed to the disk before the process ends).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SETUPS = ("fake_spectra", "skewerjax_cpu", "skewerjax_gpu")
SETUP_NAMES = {"fake_spectra": "fake_spectra", "skewerjax_cpu": "SkewerJAX, CPU", "skewerjax_gpu": "SkewerJAX, GPU"}
SNAP = 25
AXES = {"x": 1, "y": 2, "z": 3}  # the axis of the skewers: every configuration is run along each, its runs averaged
AXIS = 2  # along y: the default
RES_KMS = 3.0  # fake_spectra's res: the pixels of every run
LINE_SETS = {
    "lya": dict(name="Lyα", fake_spectra=(("H", 1, 1215),), skewerjax=("HI-LyA",)),
    "lya_si3": dict(name="Lyα + Si III 1206", fake_spectra=(("H", 1, 1215), ("Si", 3, 1206)), skewerjax=("HI-LyA", "SiIII-1206")),
}
"""The lines of a run: fake_spectra's ``get_tau`` arguments, in this order, and the same lines in SkewerJAX (one
``LineBundle``, the first the reference line)."""
FS_LINES = LINE_SETS["lya_si3"]["fake_spectra"]  # Lya, Si III 1206
LINE_IDS = LINE_SETS["lya_si3"]["skewerjax"]
ORDERS = ("shuffled", "lattice")  # the order fake_spectra receives the sightlines in
SHUFFLE_SEED = 20261201
TILE_SIZE = 1024  # SkewerJAX's default (stream.snapshot_optical_depth)
GUARD_GB = float(os.environ.get("SKEWERJAX_FS_GUARD_GB", "3.0"))  # the memory guard: the run ends below this available memory
GUARD_EXIT = 77
GUARD_PREFIX = "SKEWERJAX_FS_MEMORY_GUARD "
MARK_PREFIX = "SKEWERJAX_FS_MARK "  # a stage marker: "<t> <name>"
PROGRESS_PREFIX = "SKEWERJAX_FS_PROGRESS "  # the engine's progress: "<what> <done>/<total>"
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


def run_id(sim: str, n: int, setup: str, axis: str = "y", lines: str = "lya_si3", cpus: str = "all") -> str:
    """The identifier of a run, its record's file name: ``<sim>_n<nnnn>_<axis>_<lines>_<cpus>_<setup>``."""
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}, got {setup!r}.")
    if axis not in AXES:
        raise ValueError(f"axis must be one of {tuple(AXES)}, got {axis!r}.")
    if lines not in LINE_SETS:
        raise ValueError(f"lines must be one of {tuple(LINE_SETS)}, got {lines!r}.")
    return f"{sim}_n{int(n):04d}_{axis}_{lines}_{cpus}_{setup}"


def run_config(
    sim: str,
    n: int,
    setup: str,
    axis: str = "y",
    *,
    lines: str = "lya_si3",
    cpus: str = "all",
    cpu_list=None,
    order: str = "shuffled",
    save_tau: bool = False,
    save_dir: str | None = None,
    sweeps=(),
) -> dict:
    """The configuration of one run (the worker's input, stored in its record). ``cpus``: the name of its CPU set
    (``campaign.CPU_SETS``), ``cpu_list`` its logical CPUs (the launcher pins the process to them); ``order``: the order
    fake_spectra receives the sightlines in (``ORDERS``); ``save_tau``: write the tau of every skewer to ``save_dir``."""
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}.")
    return dict(
        id=run_id(sim, n, setup, axis, lines, cpus),
        sim=sim,
        snap=SNAP,
        n=int(n),
        n_skewers=int(n) ** 2,
        setup=setup,
        axis=axis,
        lines=lines,
        line_ids=list(LINE_SETS[lines]["skewerjax"]),
        cpus=cpus,
        cpu_list=None if cpu_list is None else [int(c) for c in cpu_list],
        order=order if setup == "fake_spectra" else None,
        seed=SHUFFLE_SEED if setup == "fake_spectra" and order == "shuffled" else None,
        res_kms=RES_KMS,
        tile_size=TILE_SIZE,
        save_tau=bool(save_tau),
        save_dir=None if save_dir is None else str(save_dir),
        sweeps=sorted(set(sweeps)),
    )


def skewer_points(n: int, box: float, axis: str = "y") -> np.ndarray:
    """(n^2, 3) [cMpc]: a point of each skewer along ``axis``, its coordinate along the axis 0 and the other two
    (i + 1/2) box / n (``modes.nested_grid``, in the order of the axes)."""
    from skewerjax.simulations.modes import nested_grid

    U, V = nested_grid(int(n), box)
    cofm = np.zeros((U.size, 3))
    cofm[:, [k for k in range(3) if k != AXES[axis] - 1]] = np.column_stack([U, V])
    return cofm


def shuffle_order(n_skewers: int, seed: int = SHUFFLE_SEED) -> np.ndarray:
    """The permutation fake_spectra's sightlines are handed over in: sightline i of its list is skewer ``perm[i]`` of the
    lattice."""
    return np.random.default_rng(int(seed)).permutation(int(n_skewers))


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


# --------------------------------------------------------------------------- the time spent compiling
class CompileClock:
    """The seconds this process spends compiling, from the codes' own events: JAX's tracing, lowering to MLIR and the
    backend's compilation (``jax.monitoring`` duration events ``/jax/core/compile/*``) and numba's compilation (the
    outermost ``numba:compile`` events of each thread). Summed over the threads that compile (the tiles' host threads
    compile numba and JAX kernels while others work), so the total can exceed the wall time it adds to the run.
    Create it once the codes are imported and before they compile (``run``)."""

    def __init__(self):
        self.s, self.n = defaultdict(float), defaultdict(int)
        self._lock = threading.Lock()
        self._tl = threading.local()
        import jax.monitoring as jm

        jm.register_event_duration_secs_listener(self._jax)
        try:
            from numba.core import event as ev

            clock = self

            class _Numba(ev.Listener):
                def on_start(self, event):
                    d = getattr(clock._tl, "depth", 0)
                    if d == 0:
                        clock._tl.t0 = time.perf_counter()
                    clock._tl.depth = d + 1

                def on_end(self, event):
                    clock._tl.depth = getattr(clock._tl, "depth", 1) - 1
                    if clock._tl.depth == 0:
                        clock._add("numba", time.perf_counter() - clock._tl.t0)

            ev.register("numba:compile", _Numba())
        except Exception:  # noqa: BLE001 - numba without its event API: JAX's part only
            pass

    def _add(self, key: str, seconds: float):
        with self._lock:
            self.s[key] += float(seconds)
            self.n[key] += 1

    def _jax(self, event: str, duration: float, **_):
        if event.startswith("/jax/core/compile/"):
            self._add("jax:" + event.rsplit("/", 1)[-1].replace("_duration", ""), duration)

    def summary(self) -> dict:
        with self._lock:
            s, n = dict(self.s), dict(self.n)
        return dict(total_s=float(sum(s.values())), seconds=s, events=n)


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


def _progress(what: str, done: int, total: int) -> None:
    sys.__stdout__.write(f"{PROGRESS_PREFIX}{what} {int(done)}/{int(total)}\n")
    sys.__stdout__.flush()


# --------------------------------------------------------------------------- the two codes
def run_fake_spectra(c: dict, snap_base, H, T: Stages, keep: bool = False) -> tuple:
    """fake_spectra on the skewers (module docstring): (its facts and the C engine's calls (particles, seconds), the tau
    of every skewer in the lattice's order (lines, N, n_v) when ``keep``, else None). The version is ``FS_VERSION``."""
    from skewerjax_fs.versions import FS_VERSION, FS_VERSIONS, spectra_class

    Spectra = spectra_class()  # the build of FS_VERSION

    lines = LINE_SETS[c.get("lines", "lya_si3")]["fake_spectra"]
    cofm = skewer_points(int(c["n"]), H.box_cMpc, c.get("axis", "y")) / H.code_length_cMpc  # [ckpc/h]
    order = c.get("order") or "lattice"
    perm = shuffle_order(len(cofm), c.get("seed") or SHUFFLE_SEED) if order == "shuffled" else None
    if perm is not None:
        cofm = cofm[perm]  # sightline i is skewer perm[i] of the lattice
    axis = np.full(len(cofm), AXES[c.get("axis", "y")], dtype=np.int32)
    calls = []
    with tempfile.TemporaryDirectory(prefix="fs_sweeps_") as work, contextlib.redirect_stdout(io.StringIO()):
        with T.stage("setup"):
            fs = Spectra(
                SNAP, str(snap_base), cofm, axis, res=c["res_kms"], savefile="t.hdf5", savedir=work, reload_file=True, quiet=True
            )
        engine = fs._do_interpolation_work
        total = int(fs.snapshot_set.get_n_segments()) * len(lines)
        out = sys.__stdout__  # fake_spectra's prints are swallowed; the progress goes to the launcher

        def counted(pos, *a, **k):  # the particles handed to the C engine, file by file
            t0 = time.perf_counter()
            res = engine(pos, *a, **k)
            calls.append((int(np.shape(pos)[0]), time.perf_counter() - t0))
            out.write(f"{PROGRESS_PREFIX}engine {len(calls)}/{total}\n")
            out.flush()
            return res

        fs._do_interpolation_work = counted
        snap, gas = fs.snapshot_set, fs.gasprop
        targets = [
            (snap, "get_data", "io"),
            (snap, "get_smooth_length", "physics"),
            (snap, "get_peculiar_velocity", "physics"),
            (gas, "get_code_rhoH", "physics"),
            (gas, "get_temp", "physics"),
            (gas, "get_reproc_HI", "physics"),
            (fs, "get_mass_frac", "physics"),
            (fs, "_do_interpolation_work", "engine"),
        ]
        if getattr(gas, "absnap", snap) is not snap:  # its reads through another object: timed as I/O too
            targets.append((gas.absnap, "get_data", "io"))
        try:
            with T.patched(*targets), T.stage("other"):
                taus = [np.asarray(fs.get_tau(*line)) for line in lines]
        finally:
            fs._do_interpolation_work = engine
    facts = dict(
        nbins=int(fs.nbins),
        dvbin=float(fs.dvbin),
        vmax=float(fs.vmax),
        kernel=int(fs.kernel_int),
        tautail=float(fs.tautail),
        tautail_metals=float(fs.tautail * FS_VERSIONS[FS_VERSION]["metal_tautail_factor"]),  # bee01c8: tautail / 1000
        fs_version=FS_VERSION,
        n_files=int(fs.snapshot_set.get_n_segments()),
        order=order,
        tau_bytes=int(sum(t.nbytes for t in taus)),
        tau_shape=[len(taus), *taus[0].shape],
        tau_dtype=str(taus[0].dtype),
        engine_calls=dict(particles=[p for p, _ in calls], seconds=[round(s, 4) for _, s in calls]),
    )
    kept = None
    if keep:  # outside the measurement (the caller's): back to the lattice's order
        kept = np.empty((len(taus), *taus[0].shape), dtype=taus[0].dtype)
        for j, t in enumerate(taus):
            if perm is None:
                kept[j] = t
            else:
                kept[j][perm] = t
    del taus, fs
    return facts, kept


def _skewerjax_calls(reader, n: int, devices, T: Stages, marker=None, axis: str = "y", lines: str = "lya_si3", keep=False):
    """SkewerJAX's stream route on n^2 skewers (module docstring), timed in ``T``: (pass info, tiles info, facts, the tau
    (lines, N, n_v) when ``keep``, else None)."""
    from skewerjax.core import LineBundle
    from skewerjax.simulations import stream as st

    H = reader.header
    L = H.box_cMpc
    nbins, dv = H.pixel_grid(RES_KMS)
    v = (np.arange(nbins) + 0.5) * dv
    ids = list(LINE_SETS[lines]["skewerjax"])
    bundle = LineBundle(ids, ref_line_id=ids[0])
    cofm = skewer_points(n, L, axis)
    with T.stage("frame"):
        paths, frame = st.box_skewers(cofm, AXES[axis], L, H.cosmology(), H.a, frame_spacing=L / nbins)
    with T.stage("tiling"):
        tile_of = st.tile_skewers(paths, TILE_SIZE)
    n_tiles = int(tile_of.max()) + 1
    every = max(1, n_tiles // 50)
    done = [0]

    def on_tile(*_):  # the progress for the launcher, every ~2 % of the tiles
        done[0] += 1
        if done[0] % every == 0 or done[0] == n_tiles:
            _progress("tiles", done[0], n_tiles)

    with T.stage("pass"):
        store, pinfo = st.stream_cells(reader, paths, tile_of, list(bundle.species_keys), {"run": {}}, marker=marker)
    with T.stage("tiles"):
        taus, tinfo = st.tiles_optical_depth(
            store,
            "run",
            paths,
            tile_of,
            frame,
            v,
            bundle,
            velocity_period=nbins * dv,
            a_eff=float(H.a),
            hubble_flow="linear",
            aH_ref=float(H.velfac_kms_per_cMpc),
            engines={"tau": list(devices)},
            on_tile=on_tile,
        )
    facts = dict(
        nbins=int(nbins),
        dvbin=float(dv),
        frame_points=int(np.shape(frame.s_grid)[1]),
        n_tiles=n_tiles,
        tau_bytes=int(taus["tau"].nbytes),
        tau_shape=list(taus["tau"].shape),
        tau_dtype=str(taus["tau"].dtype),
        store_bytes=int(store.nbytes),
        store_components=store.nbytes_components(),
        n_cells_store=int(store.n_cells),
    )
    kept = taus["tau"] if keep else None
    del taus, store
    return pinfo, tinfo, facts, kept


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
    n_lines = max((len(x["n_contributions"]) for x in per), default=0)
    tot.update(
        n_pieces=int(sum(x["n_pieces"] for x in per)),
        n_contributions=int(sum(sum(x["n_contributions"]) for x in per)),
        n_contributions_per_line=[int(sum(x["n_contributions"][j] for x in per)) for j in range(n_lines)],
        max_contributions_bytes=int(max((x["contributions_bytes"] for x in per), default=0)),
    )
    return dict(n_tiles=tinfo["n_tiles"], total=tot, per_tile=per)


# --------------------------------------------------------------------------- one run
def run(c: dict, data_dir) -> tuple:
    """Measure the run ``c`` (``run_config``) in this process (module docstring): (its record, the tau to save or None)."""
    from skewerjax import config
    from skewerjax.simulations import ArepoHDF5Reader

    from skewerjax_fs.measure import cache_state, evict_page_cache, machine_metadata, stage_peaks
    from skewerjax_fs.versions import code_versions

    setup = c["setup"]
    lines = c.get("lines", "lya_si3")
    keep = bool(c.get("save_tau"))
    cpus = sorted(os.sched_getaffinity(0))
    if c.get("cpu_list") is not None and sorted(c["cpu_list"]) != cpus:
        raise RuntimeError(f"the process runs on CPUs {cpus}, its configuration asks for {sorted(c['cpu_list'])}.")
    gpu, clock = [], None
    if setup != "fake_spectra":
        import jax

        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        gpu = config.devices("gpu")
        if setup == "skewerjax_gpu" and not gpu:
            raise RuntimeError("skewerjax_gpu needs a GPU (configure_parallel('gpu')).")
        import skewerjax.simulations.stream  # noqa: F401 - imported before the clock: what it compiles at import is not the run's

        clock = CompileClock()
    devices = gpu if setup == "skewerjax_gpu" else config.devices("cpu") if setup == "skewerjax_cpu" else []
    sampler = guarded_sampler(gpu=setup == "skewerjax_gpu", jax_gpu=gpu)

    def mark(name: str):  # a stage marker, sampled and printed for the launcher (past fake_spectra's redirected stdout)
        sampler.mark(name)
        sys.__stdout__.write(f"{MARK_PREFIX}{sampler.now():.2f} {name}\n")
        sys.__stdout__.flush()

    mark("start")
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
        numba_threads=os.environ.get("NUMBA_NUM_THREADS"),
        cpu_set=dict(name=c.get("cpus", "all"), cpus=cpus, threads=len(cpus)),
    )
    snap_base = Path(data_dir) / c["sim"]
    reader = ArepoHDF5Reader(snap_base, SNAP)
    snapdir = Path(reader.files[0]).parent
    evict_page_cache(snapdir)
    rec["cache_fraction"] = cache_state(snapdir)
    T = Stages(marker=mark)
    t_run = time.perf_counter()
    t_mark = sampler.now()
    kept = None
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
        rec["fake_spectra"], kept = run_fake_spectra(c, snap_base, H, T, keep=keep)
    else:
        pinfo, tinfo, facts, kept = _skewerjax_calls(
            reader, int(c["n"]), devices, T, marker=mark, axis=c.get("axis", "y"), lines=lines, keep=keep
        )
        rec["pass"] = _pass_record(pinfo)
        rec["tiles"] = _tiles_record(tinfo, tinfo["t0"] - sampler.t0)
        rec["skewerjax"] = facts
    mark("done")
    rec["wall_s"] = time.perf_counter() - t_run
    rec["compile"] = clock.summary() if clock is not None else None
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
    save = None
    if keep and kept is not None:
        nbins, dv = H.pixel_grid(RES_KMS)
        save = dict(
            tau=kept,
            cofm_cMpc=skewer_points(int(c["n"]), H.box_cMpc, c.get("axis", "y")),
            v_kms=(np.arange(nbins) + 0.5) * dv,
            meta=dict(
                id=c["id"],
                sim=c["sim"],
                snap=SNAP,
                n=int(c["n"]),
                axis=c.get("axis", "y"),
                line_ids=list(LINE_SETS[lines]["skewerjax"]),
                setup=setup,
                redshift=float(H.redshift),
                a=float(H.a),
                box_cMpc=float(H.box_cMpc),
                dv_kms=float(dv),
                config=json.dumps(c),
                versions=json.dumps(rec["versions"]),
            ),
        )
    return rec, save


def save_tau(path, save: dict) -> dict:
    """Write the tau of a run (``run``'s second value) to an HDF5 file at ``path``: ``tau`` (lines, N_skewers, n_v) in
    the lattice's order (skewer i at ``cofm_cMpc[i]``, the coordinate along the axis 0), ``cofm_cMpc``, ``v_kms`` (the
    pixels' centres) and the run's metadata as attributes; written to a temporary name, flushed to the disk (fsync, so
    that no write-back reaches the next run) and renamed. Returns dict(path, bytes, seconds)."""
    import h5py

    t0 = time.perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".hdf5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("tau", data=save["tau"])
        f.create_dataset("cofm_cMpc", data=save["cofm_cMpc"])
        f.create_dataset("v_kms", data=save["v_kms"])
        for k, v in save["meta"].items():
            f.attrs[k] = v
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return dict(path=str(path), bytes=int(path.stat().st_size), seconds=time.perf_counter() - t0)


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
        out["physics"] = sum(v for k, v in s.items() if k.startswith("physics"))  # "physics", or "physics:<function>"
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
        raw["physics" if name.startswith("physics") else name] += float(np.interp(t1, t, cpu) - np.interp(t0, t, cpu))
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
    """The wall time of the tau sum of the GPU setup (its engine calls, as the host sees them: the host's planning and
    packing of the contributions, the transfers, the GPU's kernels; an upper bound on the GPU's busy time), None for a
    setup without a GPU."""
    return float(rec["tiles"]["total"]["tau_s"]) if rec["config"]["setup"] == "skewerjax_gpu" else None


def compile_seconds(rec: dict) -> float | None:
    """The seconds a SkewerJAX run spent compiling (``CompileClock``'s total, summed over threads), None for fake_spectra
    or a record without it."""
    c = rec.get("compile")
    return None if not c else float(c.get("total_s", 0.0))


def threads_of(rec: dict) -> int:
    """The threads a run was given: the CPUs of its set."""
    cs = rec.get("cpu_set") or {}
    return int(cs.get("threads") or len((rec.get("machine") or {}).get("cpu_set") or []) or 32)


# --------------------------------------------------------------------------- the records
def load_records(folder) -> dict:
    """{id: record} of every record file (``<id>.json``) in ``folder``, the common stages of each run recomputed from its
    measured ones (``summary_stages``)."""
    out = {}
    for p in sorted(Path(folder).glob("*.json")):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(r, dict) or "id" not in r:
            continue
        if r.get("status") == "ok" and "stages_s" in r:
            r["stages"] = summary_stages(r)  # from the measured stages, in this version's common stages
        out[r["id"]] = r
    return out


def interference(rec: dict) -> dict:
    """What the launcher's monitor saw around a run (``monitor.InterferenceMonitor``'s summary): dict(flagged, reasons,
    ...); flagged False when the record has none."""
    env = rec.get("environment") or {}
    mon = env.get("monitor") or {}
    return dict(
        flagged=bool(mon.get("flagged", False)),
        reasons=list(mon.get("reasons", [])),
        **{k: v for k, v in mon.items() if k not in ("flagged", "reasons")},
    )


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
    if marker.startswith("physics"):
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
    of the runs' (``_mean_tree``), their CPU-time and memory stages computed first and averaged (``derived``, which
    ``cpu_stages`` and ``stage_memory`` then return); lists (the timelines) from the run along y, or the
    first. Plus ``runs`` {axis: record}, ``n_runs`` and ``spread``: (min, max) over the runs of the total wall time
    (``wall``), the CPU time (``cpu_s``) and the peak anonymous memory (``anon_GB``); ``flagged``: the axes whose run the
    launcher's monitor flagged (``interference``)."""
    runs = sorted(runs, key=lambda r: "yxz".index(r["config"].get("axis", "y")))
    for r in runs:
        if "derived" not in r:
            r["derived"] = dict(cpu=cpu_stages(r), memory=stage_memory(r))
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
        flagged=[r["config"].get("axis", "y") for r in runs if interference(r)["flagged"]],
    )
    return out


def main(argv=None):  # the worker: one run in its own process, its record as JSON on the last line of its output
    import argparse

    ap = argparse.ArgumentParser(description="One run of the scaling campaign (a worker; scripts/run_scaling.py launches it).")
    ap.add_argument("config", help="the configuration, JSON (run_config)")
    ap.add_argument("--data", required=True, help="the folder of the simulations ($SKEWERJAX_DATA)")
    a = ap.parse_args(argv)
    c = json.loads(a.config)
    from skewerjax import config

    threads = len(os.sched_getaffinity(0))  # the CPUs the launcher pinned this process to
    config.configure_parallel("gpu" if c["setup"] == "skewerjax_gpu" else "cpu", threads=threads)  # before JAX is imported
    from skewerjax_fs.measure import emit_record

    rec, save = run(c, a.data)
    if save is not None:  # after the measured run, outside it
        try:
            rec["saved"] = save_tau(Path(c.get("save_dir") or ".") / f"{c['id']}.hdf5", save)
        except Exception as e:  # noqa: BLE001 - the measurement stands; the failed save is recorded
            rec["saved"] = dict(error=f"{type(e).__name__}: {e}")
        del save
    emit_record(rec)


if __name__ == "__main__":
    main()
