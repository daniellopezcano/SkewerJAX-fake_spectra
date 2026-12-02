# SkewerJAX-fake_spectra

SkewerJAX-fake_spectra compares SkewerJAX (SkewerJAX-core) with fake_spectra (S. Bird,
https://github.com/sbird/fake_spectra), the reference code for absorption spectra from simulations, on the same
skewers, pixels and lines (Lyα and Si III 1206) through IllustrisTNG snapshots. It does two things:

- **the spectra** (notebooks 1 and 2, computed live): how both codes converge with the pixels, and every difference
  between them as one option of a SkewerJAX function. With every option at fake_spectra's value (the matched mode) the
  two codes agree to ~1e-7 in the flux; each option alone, from both ends, shows what it weighs;
- **the time and the memory** (notebooks 3 and 4, from stored records): fake_spectra and SkewerJAX's default stream
  mode, on the CPU and on the GPU, timed and sampled stage by stage on the same skewers, cold, for Lyα alone and for Lyα
  with Si III, against the number of skewers (TNG50-2, $32^2$ to $512^2$), the resolution (TNG50-4, -3, -2), the box
  size (TNG50-3, TNG100-3, TNG300-3) and the CPUs given to the run (4 performance cores to all 32 threads). The runs are
  launched by `scripts/run_scaling.py`, each in a fresh process pinned to its CPUs on a machine it watches for
  interference, and stored as one JSON record per run in `results/scaling_v2/`; the notebooks only read the records.

The first campaign (2026-11; its records were removed from `results/scaling/` on 2026-12-01 and stay in git history at `a2fd60c`: Lyα + Si III, fake_spectra's sightlines in the lattice's order, a JIT
warm-up apart; TNG50-2, snapshot 25, 3 km/s pixels, cold page cache, 32 CPU threads and an RTX 3060; the mean of the runs
along x, y and z) gave:

| skewers | fake_spectra | SkewerJAX, CPU | SkewerJAX, GPU |
|---:|---:|---:|---:|
| $512^2$ | 1,886 s, 9.8 GB | 548 s, 61.9 GB (3.4×) | 400 s, 61.8 GB (4.7×) |
| $1024^2$ | 6,228 s, 35.6 GB | 1,738 s, 77.3 GB (3.6×) | 1,193 s, 77.3 GB (5.2×) |

(wall time, peak anonymous host memory, and SkewerJAX's speed-up over fake_spectra.) Its fake_spectra was 2.7 to 3.6
times faster along x than along y and z: its static OpenMP schedule over sightlines in the lattice's order left most
threads idle on TNG's outer-fuzz files, which are slabs of the box across x. The second campaign hands fake_spectra its
sightlines shuffled, which changes nothing in its result (`tests/check.py`) and keeps its threads busy.

## Installation

Needs Linux, git, conda and a C++ compiler with OpenMP (`gcc` 12 here): fake_spectra is built from source, and without
OpenMP its `setup.py` builds a single-threaded engine, with a warning. SkewerJAX-core lives next to this repository
(`../SkewerJAX-core`, the copy SkewerJAX-stats and SkewerJAX-convergence use too); fake_spectra is this repository's git
submodule `external/fake_spectra`, pinned at the commit the results were measured with (`ff5844d`, version 2.3.0).
Both SkewerJAX repositories are private: cloning them needs a GitHub account with access to them (an SSH key, as
below, or HTTPS with a token).

```bash
git clone --recurse-submodules git@github.com:daniellopezcano/SkewerJAX-fake_spectra.git
cd SkewerJAX-fake_spectra
bash scripts/install.sh          # everything below, then tests/check.py (~10 min the first time)
conda activate sjx-fs
```

`scripts/install.sh` (`--help`; `--env NAME` for another environment name, `--no-check`):

1. fetches the submodule and its own submodule, fake_spectra's CLOUDY tables (`git submodule update --init
   --recursive`: needed when the clone was made without `--recurse-submodules`);
2. clones SkewerJAX-core into `../SkewerJAX-core` when it is not there, from the same GitHub account as this clone
   (`$SKEWERJAX_CORE_URL` to give another URL). An existing clone is left as it is: `tests/check.py` says whether its
   package code is that of the results;
3. creates the conda environment `sjx-fs` from `environment.yml` (Python 3.11 and the validated versions; fake_spectra
   built from `external/fake_spectra`, SkewerJAX-core and this repository editable). When the environment exists, it
   installs the three into it again instead;
4. registers the notebooks' Jupyter kernel `sjx-fs`;
5. runs `tests/check.py` (below).

The same by hand, from the repository root:

```bash
git submodule update --init --recursive                                  # fake_spectra @ ff5844d, with its CLOUDY tables
git clone git@github.com:daniellopezcano/SkewerJAX-core.git ../SkewerJAX-core   # when not there already
conda env create -f environment.yml                                      # the environment sjx-fs
conda activate sjx-fs
python -m ipykernel install --user --name sjx-fs --display-name sjx-fs   # the notebooks' kernel
python tests/check.py
```

Without conda, in a Python 3.11 environment with the versions of `environment.yml`: `pip install ./external/fake_spectra
-e ../SkewerJAX-core -e ".[dev,notebooks]"`.

**Updating.** `git pull --recurse-submodules` (or `git pull` then `git submodule update --init --recursive`), then
`bash scripts/install.sh` again: the installed fake_spectra is built from `external/fake_spectra`, not linked to it, so
a new submodule commit needs that reinstallation.

## How to verify

```bash
python tests/check.py            # ~20 s with the data: the installation, the versions, one TNG50-4 check
python tests/check.py --strict   # the same, with a version difference counted as a failure
```

`tests/check.py` checks, in three steps (exit status 1 on a failure):

1. **install**: SkewerJAX-core, fake_spectra and this package import, and fake_spectra's C engine is linked to OpenMP.
   It also reports what the scaling runs use besides: NVML (the GPU's memory), `fincore` (the page cache), a GPU
   visible to JAX (needed by the `skewerjax_gpu` runs only) and the snapshots in `$SKEWERJAX_DATA`;
2. **versions**: the installed codes against those the stored results were measured with (`skewerjax_fs/versions.py`,
   `VALIDATED`): fake_spectra 2.3.0 built from commit `ff5844d` of the submodule `external/fake_spectra`; SkewerJAX-core at commit
   `89e8624` (its package code: a later commit that changes only its docs, tests or notebooks passes); Python 3.11 and
   the JAX, NumPy, SciPy, h5py, numba and ExoJAX of `environment.yml`. A difference is a **warning**: everything still
   runs, but its times, memory and spectra need not be those of `results/` and of the notebooks. It also lists the
   versions recorded in `results/scaling_v2/`;
3. **TNG**: 4 × 4 skewers along y through TNG50-4 snapshot 25, Lyα and Si III on 3 km/s pixels, by fake_spectra and by
   SkewerJAX's stream route: the matched mode agrees with fake_spectra (rms ΔF < 1e-6 for each line) and the default
   mode gives a finite τ with 0.3 < ⟨F_Lyα⟩ < 0.99. Skipped (not failed) without the snapshot.

**Continuous integration.** On every push and pull request (`.github/workflows/ci.yml`), on a clean runner without data
or GPU: the pre-commit hooks on every file, and the installation exactly as above (`bash scripts/install.sh`, which ends
with `tests/check.py`; its TNG step skips). SkewerJAX-core is a private repository, which the workflow's own token
cannot read: give it a fine-grained personal access token with read access to the contents of SkewerJAX-core, as the
repository secret `SKEWERJAX_CORE_TOKEN` (Settings → Secrets and variables → Actions). Without it the installation job
is skipped with a warning. Locally: `pre-commit install` once, then the hooks run on every commit (`pre-commit run
--all-files`: ruff, nbstripout, file checks; the records of `results/` are skipped).

## Running the scaling comparison

```bash
python scripts/run_scaling.py plan --list            # the 126 runs of the campaign, their status, a rough time (~12 h here)
python scripts/run_scaling.py check                  # is the machine quiet? its CPUs and the CPU sets
python scripts/run_scaling.py smoke                  # a 2-minute test of the whole chain on TNG50-4 (logs/smoke/)
screen -dmS sjx python scripts/run_scaling.py run    # every pending run, in order, in the background
python scripts/run_scaling.py status                 # from any terminal: the run in progress, its stage, failures and why
python scripts/run_scaling.py run --sweeps A --lines lya     # a subset (--sweeps --sims --sides --axes --lines --cpus --setups --ids)
```

- **The campaign** (`skewerjax_fs/campaign.py`): four sweeps, each varying one thing. **A**: TNG50-2, n = 32 ... 512
  skewers per side; **B**: TNG50-4, -3, -2 at $512^2$ (the cells, same box); **C**: TNG50-3, TNG100-3, TNG300-3 at
  $512^2$ (the box: 35, 75, 205 Mpc/h); **D**: TNG50-2 at $512^2$ on the CPU sets P4, P8, P8HT, P8E16 and all (4 and 8
  performance cores, the 8 with their hyperthreads, every physical core, every logical CPU; `run_scaling.py check` lists
  them). Every configuration: three setups (`fake_spectra`, `skewerjax_cpu`, `skewerjax_gpu`); A, B and C for two
  line sets (Lyα; Lyα + Si III 1206), D for Lyα; A with the skewers along x, y and z (its spread checks that one axis
  is enough), B, C and D along y: 126 runs, a configuration shared by several sweeps run once.
  The runs of TNG50-2 at $512^2$ with SkewerJAX on the GPU (Lyα + Si III, every CPU) keep their spectra in
  `results/skewers/` (8.3 GB, git-ignored); no other run stores a spectrum.
- **One run** (`skewerjax_fs/sweeps.py`, its docstring has the details): a fresh process pinned to the CPUs of its set
  (`taskset`), every thread pool sized to them; the snapshot dropped from the page cache first (cold); no warm-up:
  SkewerJAX compiles inside the run, as a first call does, and the seconds it spends compiling are recorded;
  fake_spectra receives its sightlines shuffled; the stages timed exclusively; the process's memory, CPU time, disk reads
  and GPU memory sampled every 0.05 s with a marker at every stage. A **memory guard** ends a run when the system's
  available memory falls below 3 GB (`SKEWERJAX_FS_GUARD_GB`).
- **A quiet machine** (`skewerjax_fs/monitor.py`). Before every run the launcher waits until the machine is quiet (other
  processes below one core, at least 90 GB available, nobody else on the GPU, the data disk idle; `--max-wait-h`, then
  it stops and says why). During the run it watches the machine from its own process: other processes' CPU and memory,
  swap, the GPU's other users, the data disk's traffic beyond the run's reads, the clock and the temperature of the
  run's CPUs. A limit exceeded for 30 s flags the run (status still "ok", the reasons and the culprits in its record;
  `run --redo-flagged` measures it again). A run that does not finish gets a record with the cause (the memory guard,
  the OOM killer, a timeout, an exception, the launcher stopped) and what else used the machine.
- **Resumable.** A run whose record says `ok`, `out_of_memory` or `skipped` is not repeated; `error`, `timeout` (12 h,
  `--timeout-h`) and `interrupted` (Ctrl-C or a signal stops the run in progress cleanly) run again. Records go to
  `--out` (default `results/scaling_v2/<id>.json`); the launcher's `runs.log`, `status.md`, `status.json`,
  `current.json` (the run in progress, its stage and progress) and one log per run go to `--logs` (default
  `logs/scaling_v2/`, git-ignored). One launcher at a time (`launcher.lock`).
- **The same versions.** The launcher warns before it starts when the installed codes differ from those of
  `skewerjax_fs/versions.py` (`tests/check.py`, step 2): new runs would then not be comparable with the stored ones.

## Notebooks

Run from `notebooks/` with the kernel `sjx-fs`, one at a time (notebooks 1 and 2 use every core). Runtimes measured
headless on an i9-13900KF (32 threads).

| notebook | what it demonstrates | runtime | data |
|---|---|---:|---|
| `1_convergence_along_LoS` | one TNG50-2 skewer through the middle of the box: $\tau$ and $F$ of fake_spectra, the matched mode and the default on 6 nested pixel grids, each against its own finest grid and against fake_spectra; the default's pixels and path sampling varied apart | 10 min | TNG50-2 |
| `2_differences` | one TNG50-2 skewer at 0.1 km/s: the default (stream) mode against the matched mode (fake_spectra); every option alone from both ends, in four families (box conventions, constants, gas physics, algorithm); the chain from one mode to the other; the root causes | 2 min | TNG50-2 |
| `3_scaling_test_time` | the time of every stage of fake_spectra and of SkewerJAX's stream mode (CPU, GPU), for Lyα and for Lyα + Si III 1206, against the number of skewers, the resolution, the box size and the CPU set (sweeps A-D), the mean of the runs along x, y, z; the CPU time; what the second line costs; what SkewerJAX's time is made of; what the monitor saw | 1 min | `results/scaling_v2/` |
| `4_scaling_test_mem` | the memory of every stage, host and GPU, of the same runs: timelines, peaks per stage, scaling along the four sweeps, what SkewerJAX's memory is made of | 1 min | `results/scaling_v2/` |

## Results

| folder | what |
|---|---|
| `results/scaling_v2/` | the records of the second campaign, which notebooks 3 and 4 read (`scripts/run_scaling.py`; empty until it runs): one JSON file per run, `<simulation>_n<n>_<axis>_<lines>_<cpus>_<setup>.json`: its configuration and status, the machine, the CPU set and the versions, the stages, the seconds spent compiling, the sampled timeline and the peaks, and `environment`: the check of the machine before the run and the monitor's summary and timeline during it |
| `results/skewers/` | the spectra of the runs of `campaign.SAVE_TAU` (HDF5: `tau` (lines, skewers, pixels) in the lattice's order, `cofm_cMpc`, `v_kms`, the run's metadata; git-ignored) |
| `skewerjax_fs/v1_times.json` | the wall time of every run of the first campaign (2026-11), for the launcher's estimates; its 126 records were in `results/scaling/` (removed 2026-12-01, in git history at `a2fd60c`): Lyα + Si III 1206, both sweeps up to $1024^2$, measured with fake_spectra 2.3.0 (`ff5844d`) and SkewerJAX-core 0.1.0 (`89e8624`), the versions of `skewerjax_fs/versions.py` (i9-13900KF, 32 threads, 125 GiB; RTX 3060, 12 GB). One JSON file per run, `<simulation>_n<n>_<axis>_<setup>.json`: its configuration and status, the machine and the versions, the stages, the sampled timeline and the peaks |

## Pipeline

SkewerJAX-core's ingredients, and fake_spectra, the external reference:

<!-- BEGIN pipeline -->
```mermaid
flowchart LR
    subgraph core_band["core"]
        lines["<b>lines</b><br/>LineBundle<br/><code>skewerjax.core.lines</code>"]
        cosmology["<b>cosmology</b><br/>Cosmology, a(x)<br/><code>skewerjax.core.cosmology</code>"]
        skewers["<b>skewers</b><br/>SkewerBundle; lattice of paths<br/><code>skewerjax.core.skewers</code>"]
        fields["<b>gas cells</b><br/>Cells: n, T, v<br/><code>skewerjax.core.cells</code>"]
        deposition["<b>deposition</b><br/>cells → pieces<br/><code>skewerjax.core.absorbers, skewerjax.core.deposition</code>"]
        profiles["<b>line profiles</b><br/>Voigt φ_j(v) per piece<br/><code>skewerjax.core.line_profiles</code>"]
        tau["<b>optical depth</b><br/>τ(v), T = e^−τ<br/><code>skewerjax.core.optical_depth</code>"]
    end
    subgraph simulations_band["simulations"]
        samplers["<b>toy fields</b><br/>PowerLawGRF → cells<br/><code>skewerjax.simulations.grf, skewerjax.simulations.toy_cells</code>"]
        simulation["<b>simulation outputs</b><br/>TNG snapshot → cells<br/><code>skewerjax.simulations.snapshot_cells</code>"]
    end
    fake_spectra["<b>fake_spectra</b><br/>external reference<br/><code>skewerjax_fs.sweeps, skewerjax_fs.pixels</code>"]
    cosmology -.->|"SkewerBundle<br/>a(x)"| skewers
    lines -.->|"Ion, get_mass_amu"| simulation
    samplers -->|"grf_cells<br/>Cells (N³)"| fields
    simulation -->|"snapshot_cells<br/>Cells (N_cells)"| fields
    fields -->|"cell_pieces, voronoi_segments"| deposition
    skewers -->|"bundle_frame, lattice_points<br/>points (N_sk, N_pt, 3)"| deposition
    deposition -->|"optical_depth_kernel"| profiles
    deposition -->|"compute_optical_depth<br/>Pieces (N_lines, N_sk, N_p)"| tau
    lines -->|"voigt_widths_GHz"| profiles
    lines -->|"frequency_offset_GHz, wrap_to_ref_line"| tau
    profiles -->|"line_profiles"| tau
    simulation -.->|"run_fake_spectra, run_fake_spectra_grids"| fake_spectra
    fake_spectra -.->|"compute_optical_depth"| tau
```
<!-- END pipeline -->

## Repository layout

```
SkewerJAX-fake_spectra/
  skewerjax_fs/       the package (below)
  scripts/            install.sh: the installation; run_scaling.py: launches the scaling runs and stores their records
  notebooks/          the notebooks 1-4 (outputs cleared; the table above)
  results/            the records of the scaling runs (the table above)
  tests/              check.py: the installation, its versions, two TNG50-4 checks
  external/           fake_spectra: the git submodule, upstream at the validated commit ff5844d
  .github/workflows/  ci.yml: the hooks, the installation and check.py, on every push
  environment.yml     the conda environment sjx-fs;  pyproject.toml: the package and ruff
  .pre-commit-config.yaml   ruff, nbstripout and file checks before every commit (pre-commit install)
```

<!-- BEGIN tree -->
```
skewerjax_fs/                 # SkewerJAX-fake_spectra: SkewerJAX against fake_spectra, the reference code for …
├── dag.py                    # The pipeline of SkewerJAX-fake_spectra as data: SkewerJAX-core's specification …
├── campaign.py               # The scaling campaign of notebooks 3 and 4 (the second one, 2026-12): which runs …
├── measure.py                # The measurement tools of a run (``sweeps.run``) and of its launcher …
├── monitor.py                # The machine around a run: is it quiet before the run starts, and did anything else …
├── pixels.py                 # How the spectra converge with the pixels (notebook 1): fake_spectra on several …
├── plotting.py               # The figures of the notebooks, in the style of SkewerJAX-core …
├── report.py                 # The tables of notebooks 3 and 4, as Markdown, from the rows of ``campaign.rows`` …
├── sweeps.py                 # The speed and memory of SkewerJAX's stream mode against fake_spectra (notebooks 3 …
├── switches.py               # The default (stream) mode against the matched mode, one option at a time (notebook …
└── versions.py               # The versions of the two codes and of their dependencies that the stored results …
```
<!-- END tree -->

## Sibling repositories

| repository | package | content | depends on |
|---|---|---|---|
| SkewerJAX-core | `skewerjax` | τ and F from fields, the matched mode's options (`skewerjax.simulations.modes`), the streaming route, the figure style | — |
| SkewerJAX-stats | `skewerjax_stats` | the summary statistics | core |
| **SkewerJAX-fake_spectra** (this one) | `skewerjax_fs` | the comparison with fake_spectra | core + fake_spectra |
| SkewerJAX-convergence | `skewerjax_convergence` | production runs and the convergence studies | core + stats |

## Data and paths

| variable | default | what |
|---|---|---|
| `SKEWERJAX_DATA` | `/home/STORAGE` | the snapshots: `TNG50-4/`, `TNG50-3/`, `TNG50-2/`, `TNG100-3/`, `TNG300-3/` (snapshot 25, `snapdir_025/`); read only. The cold protocol drops their files from the page cache (`posix_fadvise`, nothing written) |
| `JAX_PLATFORMS` | `cpu` in the notebooks and `tests/check.py` | the runs set their own (`cuda,cpu` for `skewerjax_gpu`, the GPU without preallocation) |
| `SKEWERJAX_FS_GUARD_GB` | `3.0` | the memory guard of the scaling runs: a run ends when the available memory falls below it |
| `SKEWERJAX_FS_RESULTS` | `../results/scaling_v2` | the records notebooks 3 and 4 read (e.g. `logs/smoke/results` to look at a smoke test) |

The TNG snapshots come from the IllustrisTNG public data release (https://www.tng-project.org/data/).

## Provenance

Version 0.1.0 starts this repository from SkewerJAX at commit `92a5196` (2026-11-23): its `comparison` subpackage, the
figures of its notebooks 12–16 and those notebooks. They have since been rewritten for SkewerJAX-core's stream route
as notebooks 1–4, and the code that only the earlier notebooks used has been removed (CHANGELOG.md).

## License

MIT (LICENSE). fake_spectra (MIT, © Simeon Bird) is a git submodule: a reference to its upstream repository, fetched
from there by the installation, not distributed here.
