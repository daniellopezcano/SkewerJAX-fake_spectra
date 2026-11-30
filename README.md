# SkewerJAX-fake_spectra

SkewerJAX-fake_spectra compares SkewerJAX (SkewerJAX-core) with fake_spectra (S. Bird,
https://github.com/sbird/fake_spectra), the reference code for absorption spectra from simulations, on the same
skewers, pixels and lines (Lyα and Si III 1206) through IllustrisTNG snapshots. It does two things:

- **the spectra** (notebooks 1 and 2, computed live): how both codes converge with the pixels, and every difference
  between them as one option of a SkewerJAX function. With every option at fake_spectra's value (the matched mode) the
  two codes agree to ~1e-7 in the flux; each option alone, from both ends, shows what it weighs;
- **the time and the memory** (notebooks 3 and 4, from stored records): fake_spectra and SkewerJAX's default stream
  mode, on the CPU and on the GPU, timed and sampled stage by stage on the same skewers, cold, against the number of
  skewers (TNG50-2, $2^2$ to $1024^2$) and against the simulation (TNG50-4, -3, -2). The runs are launched by
  `scripts/run_scaling.py`, each in a fresh process, and stored as one JSON record per run in `results/scaling/`; the
  notebooks only read the records.

In short (TNG50-2, snapshot 25, Lyα + Si III on 3 km/s pixels, cold page cache, 32 CPU threads and an RTX 3060; the
mean of the runs along x, y and z; `results/scaling/`, notebooks 3 and 4):

| skewers | fake_spectra | SkewerJAX, CPU | SkewerJAX, GPU |
|---:|---:|---:|---:|
| $512^2$ | 1,886 s, 9.8 GB | 548 s, 61.9 GB (3.4×) | 400 s, 61.8 GB (4.7×) |
| $1024^2$ | 6,228 s, 35.6 GB | 1,738 s, 77.3 GB (3.6×) | 1,193 s, 77.3 GB (5.2×) |

(wall time, peak anonymous host memory, and SkewerJAX's speed-up over fake_spectra.)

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
   versions recorded in `results/scaling/`;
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
python scripts/run_scaling.py --dry-run                        # the plan, and what is already stored
python scripts/run_scaling.py                                  # every pending run: both sweeps, x, y, z (~19 h here)
python scripts/run_scaling.py --sweep 1 --sides 2 4 8 --axes y # a subset
python scripts/run_scaling.py --setups fake_spectra skewerjax_cpu   # without the GPU runs
```

- **The runs.** Sweep 1: TNG50-2, n = 2, 4, ..., 1024 skewers per side ($n^2$ skewers); sweep 2: TNG50-4 and TNG50-3
  (with TNG50-2 from sweep 1) at n = 512 and 1024, wherever sweep 1 ran every setup. Each configuration runs with the
  three setups (`fake_spectra`, `skewerjax_cpu`, `skewerjax_gpu`) and with the skewers along x, y and z: 126 runs. They
  go by n ascending, so the small configurations are complete before the large ones start.
- **One run** (`skewerjax_fs.sweeps`, its docstring has the details): a fresh process; the snapshot dropped from the
  page cache first (cold); for SkewerJAX, a JIT warm-up on TNG50-4 that is not part of the measured run; the stages
  timed exclusively; the process's memory, CPU time, disk reads and GPU memory sampled every 0.05 s with a marker at
  every stage. A **memory guard** ends a run when the system's available memory falls below 3 GB
  (`SKEWERJAX_FS_GUARD_GB`): it is stored as `out_of_memory`, and the larger n of that setup in sweep 1 as `skipped`. No spectrum is
  stored, only times, memory and sizes.
- **Resumable.** A run whose record exists with status `ok`, `out_of_memory` or `skipped` is not repeated; a failed one
  (`error`, `timeout`: 8 h, `--timeout-h`) runs again. To measure everything again, move `results/scaling/` away first.
  Records go to `--out` (default `results/scaling/<id>.json`, written atomically at the end of each run); the launcher's
  log `runs.log`, a table `status.md` and one log per run go to `--logs` (default `logs/scaling/`, git-ignored).
- **A quiet machine.** The times are wall times: run on a machine that does nothing else, in `screen` or `tmux` so
  that a lost connection does not stop it (`screen -dmS sjx_runs python scripts/run_scaling.py`).
- **The same versions.** `scripts/run_scaling.py` warns before it starts when the installed codes differ from those of
  the stored records (`tests/check.py`, step 2): new runs would then not be comparable with them.

## Notebooks

Run from `notebooks/` with the kernel `sjx-fs`, one at a time (notebooks 1 and 2 use every core). Runtimes measured
headless on an i9-13900KF (32 threads).

| notebook | what it demonstrates | runtime | data |
|---|---|---:|---|
| `1_convergence_along_LoS` | one TNG50-2 skewer through the middle of the box: $\tau$ and $F$ of fake_spectra, the matched mode and the default on 6 nested pixel grids, each against its own finest grid and against fake_spectra; the default's pixels and path sampling varied apart | 10 min | TNG50-2 |
| `2_differences` | one TNG50-2 skewer at 0.1 km/s: the default (stream) mode against the matched mode (fake_spectra); every option alone from both ends, in four families (box conventions, constants, gas physics, algorithm); the chain from one mode to the other; the root causes | 2 min | TNG50-2 |
| `3_scaling_test_time` | the time of every stage of fake_spectra and of SkewerJAX's stream mode (CPU, GPU), Lyα and Si III 1206, against the number of skewers (TNG50-2, shown from $32^2$ to $1024^2$) and the simulation (TNG50-4, -3, -2, at $1024^2$), the mean of the runs along x, y, z; why fake_spectra's runs along x are faster; the CPU time | 1 min | `results/scaling/` |
| `4_scaling_test_mem` | the memory of every stage, host and GPU, of the same runs: timelines, peaks per stage, scaling | 1 min | `results/scaling/` |

## Results

| folder | what |
|---|---|
| `results/scaling/` | the 126 records that notebooks 3 and 4 read: Lyα + Si III 1206, both sweeps up to $1024^2$, measured with fake_spectra 2.3.0 (`ff5844d`) and SkewerJAX-core 0.1.0 (`89e8624`), the versions of `skewerjax_fs/versions.py` (i9-13900KF, 32 threads, 125 GiB; RTX 3060, 12 GB). One JSON file per run, `<simulation>_n<n>_<axis>_<setup>.json`: its configuration and status, the machine and the versions, the stages, the sampled timeline and the peaks |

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
  tests/              check.py: the installation, its versions, one TNG50-4 check
  external/           fake_spectra: the git submodule, upstream at the validated commit ff5844d
  .github/workflows/  ci.yml: the hooks, the installation and check.py, on every push
  environment.yml     the conda environment sjx-fs;  pyproject.toml: the package and ruff
  .pre-commit-config.yaml   ruff, nbstripout and file checks before every commit (pre-commit install)
```

<!-- BEGIN tree -->
```
skewerjax_fs/                 # SkewerJAX-fake_spectra: SkewerJAX against fake_spectra, the reference code for …
├── dag.py                    # The pipeline of SkewerJAX-fake_spectra as data: SkewerJAX-core's specification …
├── measure.py                # The measurement tools of a run (``sweeps.run``) and of its launcher …
├── pixels.py                 # How the spectra converge with the pixels (notebook 1): fake_spectra on several …
├── plotting.py               # The figures of the notebooks, in the style of SkewerJAX-core …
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
| `SKEWERJAX_DATA` | `/home/STORAGE` | the snapshots: `TNG50-4/`, `TNG50-3/`, `TNG50-2/` (snapshot 25, `snapdir_025/`); read only. The cold protocol drops their files from the page cache (`posix_fadvise`, nothing written) |
| `JAX_PLATFORMS` | `cpu` in the notebooks and `tests/check.py` | the runs set their own (`cuda,cpu` for `skewerjax_gpu`, the GPU without preallocation) |
| `SKEWERJAX_FS_GUARD_GB` | `3.0` | the memory guard of the scaling runs: a run ends when the available memory falls below it |

The TNG snapshots come from the IllustrisTNG public data release (https://www.tng-project.org/data/).

## Provenance

Version 0.1.0 starts this repository from SkewerJAX at commit `92a5196` (2026-11-23): its `comparison` subpackage, the
figures of its notebooks 12–16 and those notebooks. They have since been rewritten for SkewerJAX-core's stream route
as notebooks 1–4, and the code that only the earlier notebooks used has been removed (CHANGELOG.md).

## License

MIT (LICENSE). fake_spectra (MIT, © Simeon Bird) is a git submodule: a reference to its upstream repository, fetched
from there by the installation, not distributed here.
