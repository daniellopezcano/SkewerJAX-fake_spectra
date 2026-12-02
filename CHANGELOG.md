# Changelog

## Unreleased

- **The second scaling campaign, ready to run** (`results/scaling_v2/`; the first, `results/scaling/`, is kept). Nothing
  computed by either code changes; what changes is how they are called, what is varied and how the runs are watched.
  - **fake_spectra receives its sightlines shuffled** (a fixed permutation, `sweeps.shuffle_order`): its static OpenMP
    schedule over sightlines in the lattice's order left most threads idle on TNG's outer-fuzz files (slabs of the box
    across x), which made it 2.7-3.6 times slower along y and z. Its tau is the same bit for bit (`tests/check.py`, new
    step 4); the output stays in the shuffled order inside the measured run.
  - **The first campaign's records removed** from `results/scaling/` (in git history at `a2fd60c`); their wall times
    stay in `skewerjax_fs/v1_times.json` for the launcher's estimates (`campaign.V1_TIMES`).
  - **Two line sets**: Lyα alone and Lyα + Si III 1206 (`sweeps.LINE_SETS`) in sweeps A, B and C; sweep D (the CPUs)
    runs Lyα alone.
  - **No JIT warm-up**: SkewerJAX compiles inside the measured run, as a user's first call does; the seconds spent
    compiling are recorded from JAX's and numba's own events (`sweeps.CompileClock`, `record["compile"]`).
  - **New `skewerjax_fs.campaign`**: four sweeps (A: skewers, TNG50-2, $32^2$-$512^2$; B: resolution, TNG50-4/-3/-2 at
    $512^2$; C: box, TNG50-3, TNG100-3, TNG300-3 at $512^2$; D: CPUs, TNG50-2 at $512^2$ on the CPU sets P4, P8, P8HT,
    P8E16, all, read from the machine's topology), three setups; A along x, y and z (the spread checks that one axis
    is enough: SkewerJAX's axes were within 3 % in the first campaign), B, C and D along y (`SWEEPS[s]["axes"]`,
    `["lines"]`): 126 runs; new `report.axes_table`; `SAVE_TAU` keeps the spectra of
    TNG50-2 at $512^2$ with SkewerJAX on the GPU (Lyα + Si III) in `results/skewers/` (git-ignored); `rows`, the
    configurations of a sweep for the figures; `section`, a notebook section that says when its runs are not there yet.
  - **New `skewerjax_fs.monitor`**: before every run the launcher waits for a quiet machine (other processes' CPU, the
    available memory, the GPU, the data disk); during it, a thread of the launcher watches the whole machine and flags
    the run when another process interferes (the reasons and the culprits in `record["environment"]`); a failed run
    gets its cause (`diagnose`).
  - **`scripts/run_scaling.py` rewritten** with subcommands: `plan`, `check`, `smoke` (a quick test of the whole chain on
    TNG50-4), `run` (pinned to the CPU set with `taskset`, every thread pool sized to it; resumable; one launcher at a
    time; Ctrl-C stores the run in progress as "interrupted"; `--redo-flagged`) and `status` (the run in progress, its
    stage and progress, failures and their causes).
  - The worker (`sweeps`): line sets, CPU sets (`configure_parallel(threads=...)`, `measure.worker_env(threads=...)`),
    stage markers and the engine's progress printed for the launcher, the contributions per line in the record, the
    store's components, `save_tau` (after the measured run, flushed to the disk). `sweep_table`, `sweep1_sides_ok`,
    `sweep2_side` and the warm-up are gone (`campaign.rows` replaces the tables).
  - New `skewerjax_fs.report` (the notebooks' tables, with new ones for the CPU sets, the time and memory models and the
    monitor); `plotting`: `plot_sweep_threads` (the CPU sets), `plot_line_sets` (Lyα against Lyα + Si III), the compile
    time in `plot_sweep_stages`, per-row threads in `plot_sweep_cpu`, the rows' own ticks and a free normalisation in
    `plot_sweep_scaling`.
  - Notebooks 3 and 4 rewritten for the new campaign: the setups and what makes the comparison fair, the four sweeps,
    what changes with the box, the CPUs of the machine and the logic of the CPU sets; every section for both line sets,
    guarded (`campaign.section`) so that the notebooks run with whatever records exist; the "Reading" and "Summary"
    cells wait for the results.
  - `versions.VALIDATED`: SkewerJAX-core `94c7c46` (the same computation as `89e8624`, the first campaign's: one figure
    function differs). `psutil` is a dependency again (the monitor).

- Notebooks 3 and 4 refer only to the runs of `results/scaling/` (Lya and Si III 1206, up to $1024^2$ skewers; the
  tables of sweep 2 at $512^2$ removed), with the versions of the codes instead of the dates of the runs. Notebook 3
  from $32^2$ skewers on.
  - The fine stages are gone: the figure `plot_sweep_fine` (notebook 3), `sweeps.fine_stages`, and in future runs
    fake_spectra's gas physics is timed as one stage, `physics` (the stored records, with `physics:<function>`, load as
    before: the common stages sum both). No number of the notebooks changes.
  - Reference times (`plotting.time_marks`: 1 min, 1 h, 1 day, 1 week, dashed grey, those within each panel's limits,
    named on a secondary axis) on every wall-time axis: `plot_sweep_stages` (the time column), `plot_sweep_scaling`
    (panels a-d, f), `plot_sweep_timelines` (notebook 4).
  - Notebook 3 explains its two tables, the machine time (how the CPU time is measured, what it says and what not),
    and fake_spectra's spread over the axes: along y and z its threads get slabs of the box across x, along x across
    y (its static OpenMP schedule over the skewers in the lattice's order); the same skewers shuffled take 118 s along
    y instead of 227 s on TNG50-4 at $512^2$ (a separate test). The tau sum's stage is described as what it times:
    the host's planning and packing of the contributions and the device's kernels (the labels "GPU-seconds" and "on
    the GPU" said less than that).
- The repository reduced to its purpose: launching the scaling runs (`scripts/run_scaling.py`) and showing the
  comparison in notebooks 1-4. No computed number changes, and the records are written as before.
  - Removed the code that only the earlier notebooks 12-16 used: `skewerjax_fs.scaling` (the presets, the cost model,
    block C2, `measure_points`), `memory` (the memory benchmark's blocks, `gap_table`, `peak_components`), `benchmark`
    (`StageTimer`, `run_worker`) and `worker`; 25 figures of `plotting` (`plot_stage_*`, `plot_scaling_block`,
    `plot_code_comparison`, `plot_cost_model`, `plot_cpu_profile`, `plot_memory_*`, `plot_flux_checks` and their
    styles); `pixels.convergence`; `sweeps.sweep1_side_max`; `docs/performance.md`, which described the earlier study.
  - New `skewerjax_fs.measure`: what the runs still used from those modules, copied unchanged (the page cache, the
    memory sampler, the machine, the worker's environment and record, `fit_slope`). `sweeps._fake_spectra` is now
    `run_fake_spectra`. The pipeline's fake_spectra node points to `sweeps.run_fake_spectra` and
    `pixels.run_fake_spectra_grids`.
  - New `skewerjax_fs.versions`: the versions the stored results were measured with (`VALIDATED`: fake_spectra 2.3.0
    at `ff5844d`, SkewerJAX-core at `89e8624`, the packages of `environment.yml`) and `compare`, the installed ones
    against them. `code_versions` moved there from `sweeps`. `scripts/run_scaling.py` warns before it starts when they
    differ. Its default `--logs` is `logs/scaling/` (git-ignored).
  - Tests: the pytest suite was removed. `tests/check.py` checks the installation: the imports, fake_spectra's
    OpenMP build, the versions against `VALIDATED` (warnings, `--strict` failures), and the matched mode against
    fake_spectra on 4 x 4 TNG50-4 skewers. CI runs the pre-commit hooks, the installation as documented and
    `check.py`.
  - README rewritten (installation, verification, how to run and resume the scaling runs, the notebooks, the
    results). `pyproject.toml`: no pytest configuration, `psutil` and `ipympl` dropped; `environment.yml` likewise.
    `.pre-commit-config.yaml` as SkewerJAX-core's (file checks, ruff, nbstripout), skipping `results/`. The code is
    `ruff format`ted.
  - Notebooks: their kernelspec name is `sjx-fs` (it was `python3`). Notebook 1 no longer cites the removed tests or
    the old notebook 12.
- The repository under git (first commit). fake_spectra is a git submodule, `external/fake_spectra`, pinned at the
  validated commit `ff5844d` (with its own submodule, the CLOUDY tables), instead of a git-ignored clone made by hand.
  New `scripts/install.sh`: the whole installation in one command (the submodule, SkewerJAX-core cloned next to this
  repository when missing, the conda environment, the kernel, `tests/check.py`). CI installs with it; SkewerJAX-core
  being private, that job reads it with the secret `SKEWERJAX_CORE_TOKEN` and is skipped with a warning without it.
  `versions._git` reports no commit for a folder that is not a checkout (an uninitialised submodule gave this
  repository's commit).
- The scaling sweeps rerun with two lines, Lya and Si III 1206 (`sweeps.FS_LINES`, `LINE_IDS`: fake_spectra's
  `get_tau` once per line, SkewerJAX one `LineBundle` of both, Lya the reference), up to $1024^2$ skewers: `SIDES`
  2 ... 1024, `SIDES2` = (512, 1024); run configs carry `lines`; 126 runs, every one finished. Notebooks 3 and 4:
  the setups (the two lines and what the second costs each code), the sweeps (sweep 2 shown at $1024^2$, with a table
  at $512^2$: one new table cell in each), the pipeline paragraph, the stages' table, and every "Reading" and "Summary"
  cell rewritten for these runs. Figures: fake_spectra's "output" stage relabelled "tau to the output, Si III's ion
  fraction" (the rest of `get_tau`, which now holds Si III's ion fraction from its Cloudy table; `sweeps` docstring too),
  and the room below the curves of `plot_sweep_memory_scaling` (f) scaled with their span (its legend covered the
  smallest outputs); no number changes. `tests/test_sweeps.py`, `scripts/run_scaling.py`'s docstring and README updated.
- The scaling sweeps rerun with SkewerJAX-core's leaner stream route (its CHANGELOG, 2026-11-27: the reach test keeps
  no (cell, skewer) pairs, a store of 32 bytes per cell, the contributions from the crossed cells only, 4 host threads
  with a GPU engine; tau unchanged), up to $512^2$ skewers: `sweeps.SIDES` 2 ... 512, `SIDES2` = (512,).
  `memory.peak_components`: the tiles' estimate with `stream.PREP_WORKERS` and the new per-tile arrays.
  Notebooks 3 and 4: the sweeps' description, the pipeline paragraph, the "Reading" and "Summary" cells rewritten for
  these runs (means over the three axes, what changed against the runs of 2026-11-26). Figures: the legends of
  `plot_sweep_memory_scaling` (a)-(c), (f) in the lower corner with room below the curves (they covered curves), and
  more room below the curves in (a)-(c) of `plot_sweep_scaling` and `plot_sweep_cpu`; no number changes.
- Notebooks `3_scaling_test_time` and `4_scaling_test_mem` (were `14_comparison_fake_spectra_scaling` and
  `16_comparison_fake_spectra_memory`), rewritten for SkewerJAX-core's stream route: the time and the memory of every stage
  of fake_spectra (default options, its version recorded) and of SkewerJAX's default stream mode on the CPU and the GPU
  (with fake_spectra's single-epoch box: `a_eff`, the linear Hubble flow, the velocity period), Lya on 3 km/s pixels,
  against the number of skewers (TNG50-2, $2^2$ to $512^2$) and the simulation (TNG50-4, -3, -2). The runs are no
  longer made by the notebooks: `scripts/run_scaling.py` launches them (resumable, one fresh process per run, a memory
  guard) and stores one record per run in `results/scaling/`; the notebooks read them. New module `skewerjax_fs.sweeps`
  (one run, timed and sampled at once; the records' stages), the figures `plotting.plot_sweep_stages`,
  `plot_sweep_scaling`, `plot_sweep_fine`, `plot_sweep_timelines`, `plot_sweep_memory_stages`,
  `plot_sweep_memory_scaling`, and their tests (`tests/test_sweeps.py`).
- Notebook 3 revised: sweep 1 shown from $16^2$ skewers on; the time stages renamed after SkewerJAX-core's pipeline
  (`sweeps.COMMON_STAGES`: "pieces" is now "crossings" (the crossings with the Voronoi cells and their contributions),
  "other" is split into "store" (SkewerJAX's store assembly) and "output" (fake_spectra adding each file's tau to its
  output); `load_records` recomputes the stages of the stored records, the measurements are unchanged); the stage on the
  GPU hatched or dashed (`sweeps.on_gpu`), the time axes shared; a table of the host stages and the tau sum of
  SkewerJAX on the CPU against the GPU; the CPU time of every stage from the sampler (`sweeps.cpu_stages`,
  `gpu_seconds`, the figure `plotting.plot_sweep_cpu`); `plot_sweep_fine` reduced to four panels and explained
  (`sweeps.host_thread_seconds` removed).
- The scaling sweeps along the three axes of the box and up to $1024^2$ skewers: every configuration is run with the
  skewers along x, y and z (`sweeps.AXES`, `skewer_points`; run ids carry the axis, e.g. `TNG50-2_n0512_y_skewerjax_cpu`,
  and the earlier records, all along y, were renamed so); sweep 1 to n = 1024 (`SIDES`), sweep 2 at n = 512 and 1024
  (`SIDES2`, where sweep 1 ran every setup; `sweep2_side`). `scripts/run_scaling.py` runs by n ascending (sweep 1 along
  each axis, then sweep 2 at that n) and takes `--axes` and `--sides2`. Notebooks 3 and 4 show the mean of the three runs
  (`sweeps.aggregate`, `sweep_table`), the spread as bars in the totals panels (`plotting._spread_bars`) and as $\pm$ in
  the tables.
- Notebook `2_differences` (was `12_comparison_fake_spectra_results`), rewritten for SkewerJAX-core's stream route: the
  default (stream) mode against the matched mode, which stands for fake_spectra (notebook 1), on one TNG50-2 skewer at
  $dv = 0.1$ km/s with the default's $a(s)$ on as many points; both modes read from the core (`modes.mode_options`,
  `tiles_optical_depth`'s defaults); every option switched alone from both ends, in four families (box conventions,
  constants, gas physics, algorithm), with the new options of the stream route (`pieces`, `profile`, `wing_tolerance`);
  the chain from the default to the matched mode, closed bit for bit; native fake_spectra no longer runs in it. New module
  `skewerjax_fs.switches` (`mode_spec`, `switched`, `differences`, `physics_configs`, `run_spec`, `density_along`), the
  figure `plotting.plot_switch` (the curves told apart by width, colour and dash, the legend of the curves inside the
  first panel; the residuals as points in the colour of their curve, with nested grey bands from $10^{-1}$ to $10^{-7}$,
  shared with `plot_runs` through `_banded_residual_axis`), and their tests (`tests/test_switches.py`).
- Notebook `convergence_along_LoS`: one TNG50-2 skewer through the middle of the box; $\tau$ and $F$ of
  fake_spectra, the matched mode and the default on 7 pixel grids against the finest fake_spectra run, and the default
  with its sampling of the path. New module `skewerjax_fs.pixels` (`run_fake_spectra_grids`: fake_spectra's engine once per
  grid on the arrays of one read of the snapshot; the nested grids, `on_grid`, `compare`, `convergence`), the figures
  `plotting.plot_runs` (with `grid_curves`, `calculation_curves`), and their tests (`tests/test_pixels.py`; the equality of the one-read grids with
  fake_spectra's own calls on TNG50-4, marker `slow`).

## 0.1.0 — 2026-11-23

First version of SkewerJAX-fake_spectra, split from SkewerJAX at commit `92a5196` (2026-11-23), the single repository
that held the core, the summary statistics, the comparison with fake_spectra and the production runs.

**From SkewerJAX:**

- `skewerjax/comparison/scaling.py` and `memory.py` → `skewerjax_fs.scaling` and `skewerjax_fs.memory`: every point runs
  in a fresh process started by `measure_points`, which returns its record in memory (the records were JSON files in
  `benchmarks/results/`, written by `scripts/benchmarks/*.py`); the presets `quick` and `full` (`PRESETS`); block C2 through
  SkewerJAX-core's `simulations.modes.midpoint_accuracy_process` (`measure_c2`); fake_spectra's repeats apart from
  SkewerJAX's (`repeats_fs`, notebook 13), and the default against the matched mode in the agreement. The modes, the
  nested lattices and the reference skewer moved to SkewerJAX-core (`skewerjax.simulations.modes`).
- `skewerjax/comparison/benchmark.py` → `skewerjax_fs.benchmark`: the stages, `StageTimer`, the machine and the worker
  process (`run_worker`, `emit_record`); the earlier harness of `scripts/benchmarks/benchmark_fake_spectra.py` (its
  presets, suite, records and tables), which no notebook used, was dropped.
- `skewerjax/utils/plotting.py`: the figures of notebooks 12–16 and of the comparison sections of notebook 15 →
  `skewerjax_fs.plotting`, on SkewerJAX-core's style; the figures of the dropped harness (`plot_bench_*`) were dropped.
- Notebooks 12, 13 (the measurement in a fresh process; `quick`: TNG50-3, `full`: TNG50-2), 14 and 16 (measured live with
  presets instead of reading the records), and `15_why_skewerjax_beats_fake_spectra`, new: sections 0, 6 and 7 of the
  original notebook 15 (the cost model, why the matched mode beats fake_spectra, where the time goes), measured live.
- Tests: the comparison tests (the stage timer, the scaling and memory tools, the agreement with fake_spectra on TNG50-4)
  and the figures of these notebooks; the tests of the dropped harness were dropped; `tests/check.py`.
- Docs: `docs/performance.md`, the comparison part of the original (§1 cost models, §4 memory, §6 results, §8 why the
  matched mode beats fake_spectra); the design itself is SkewerJAX-core's.
- fake_spectra: cloned from upstream (`ff5844d`, version 2.3.0, the commit the original was validated with) into
  `external/` and built into the environment, instead of a local copy.
