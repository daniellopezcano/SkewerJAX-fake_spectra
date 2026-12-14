# SkewerJAX-fake_spectra

SkewerJAX-fake_spectra compares SkewerJAX (SkewerJAX-core) with fake_spectra (S. Bird,
https://github.com/sbird/fake_spectra), the reference code for absorption spectra from simulations, on the same
skewers, pixels and lines (Lyα and Si III 1206) through IllustrisTNG snapshots. It does two things:

- **the spectra** (notebooks 1 to 3, computed live): how both codes converge with the pixels, and every difference
  between them as one option of a SkewerJAX function. With every option at fake_spectra's value (the matched mode) the
  two codes agree to ~1e-7 in the flux; each option alone, from both ends, shows what it weighs. Notebook 3 puts
  SkewerJAX's default next to fake_spectra's two ways of laying an Arepo cell along a sightline: the top-hat sphere it
  uses on TNG, and its reconstruction of the Voronoi cells (`kernel="voronoi"`);
- **the memory and the time** (notebooks 4 and 5, from stored records): fake_spectra and SkewerJAX's default stream
  mode, on the CPU and on the GPU, timed and sampled stage by stage on the same skewers, cold, for Lyα alone and for Lyα
  with Si III, against the number of skewers (TNG50-2, $32^2$ to $512^2$), the resolution (TNG50-4, -3, -2), the box
  size (TNG50-3, TNG100-3, TNG300-3) and the CPUs given to the run (4 performance cores to all 32 threads). The runs are
  launched by `scripts/run_scaling.py`, each in a fresh process pinned to its CPUs on a machine it watches for
  interference, and stored as one JSON record per run (SkewerJAX's in `results/scaling_v2/`, fake_spectra's in
  `results/fs_<commit>/scaling_v2/`); the notebooks only read the records.

**Two versions of fake_spectra** (`skewerjax_fs/versions.py`, `FS_VERSIONS`). Every result was first computed with
fake_spectra `ff5844d` (upstream master, 2026-09-17). Upstream pull request #77 (head `bee01c8`, 2026-12-12) fixed what
this repository had found in it: the top hat and Voronoi kernels kept 7/8 of each cell's column in $\tau$ (now all of
it); the species masses were $A\,m_p$ instead of $A\,m_u$ (densities and $\tau$ 0.73 % low, $b$ 0.36 % low); each
cell's chord was always sampled at the same 7 points (now 16 to 256 intervals, at most $b/2$ apart); metal lines stopped
each cell at `tautail` $= 10^{-7}$ (now $10^{-10}$); and the self-shielding fit was given the total gas density instead
of the hydrogen density. Both versions are built side by side (`external/builds/fs_<commit>/`,
`scripts/build_fake_spectra.sh`), `$SKEWERJAX_FS_VERSION` picks one (default `bee01c8`), and every result of fake_spectra
is stored per version, with its commit: `results/fs_ff5844d/` holds the first ones, unchanged, and `results/fs_bee01c8/`
the same computed again. The notebooks show each fake_spectra number, table and figure for both (`ff5844d` dashed in the
figures); the notebooks as they were executed with `ff5844d` alone are kept in `notebooks/archive/fs_ff5844d/`
(git-ignored, ~40 MB). **The matched mode** (every option of SkewerJAX at fake_spectra's value) follows the version:
SkewerJAX-core's mode `"matched"` reproduces `bee01c8` and its mode `"matched_v0"` reproduces `ff5844d`
(`versions.matched_mode`). Notebook 2 measures the default against `"matched"` (its run against `ff5844d` is
`archive/fs_ff5844d/2_differences.ipynb`); notebook 1 and step 3 of `tests/check.py` compare each mode with its version.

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
sightlines shuffled, which changes nothing in its result (bit for bit) and keeps its threads busy.

The second campaign (2026-12-01/02, fake_spectra measured again with `bee01c8` on 2026-12-13 with the same SkewerJAX
records; $512^2$ skewers, 3 km/s pixels, cold page cache, all 32 threads; TNG50-2 the mean of the runs along x, y and z,
TNG300-3 along y; notebooks 4 and 5 have every configuration):

| simulation, lines | fake_spectra `ff5844d` | fake_spectra `bee01c8` | SkewerJAX, CPU | SkewerJAX, GPU |
|---|---:|---:|---:|---:|
| TNG50-2, Lyα | 385 s, 6.9 GB | 559 s, 6.9 GB | 460 s, 53.0 GB (0.8× → 1.2×) | 347 s, 53.0 GB (1.1× → 1.6×) |
| TNG50-2, Lyα + Si III | 899 s, 9.8 GB | 1,608 s, 9.8 GB | 564 s, 61.5 GB (1.6× → 2.9×) | 415 s, 61.6 GB (2.2× → 3.9×) |
| TNG300-3, Lyα | 287 s, 34.5 GB | 582 s, 34.6 GB | 264 s, 22.3 GB (1.1× → 2.2×) | 156 s, 22.2 GB (1.8× → 3.7×) |
| TNG300-3, Lyα + Si III | 495 s, 51.0 GB | 1,549 s, 51.0 GB | 401 s, 33.0 GB (1.2× → 3.9×) | 212 s, 32.0 GB (2.3× → 7.3×) |

(wall time, peak anonymous host memory, and SkewerJAX's speed-up over fake_spectra `ff5844d` → `bee01c8`.) Pull
request #77 left fake_spectra's memory as it was and made it 1.4 to 3.1 times slower at $512^2$ skewers, most with Si III;
the extra time is in its C engine (TNG50-2, Lyα + Si III: 438 → 1,146 s). With $32^2$ skewers, where reading the
snapshot dominates, both versions take the same time (+1–2 %).

## Quick start

```bash
git clone --recurse-submodules git@github.com:daniellopezcano/SkewerJAX-fake_spectra.git
cd SkewerJAX-fake_spectra
bash scripts/install.sh                  # the environment sjx-fs, fake_spectra ff5844d and bee01c8, tests/check.py
conda activate sjx-fs
export SKEWERJAX_DATA=/path/to/TNG       # TNG50-4/, TNG50-3/, TNG50-2/, TNG100-3/, TNG300-3/ with snapdir_025/
cd notebooks && jupyter lab              # kernel sjx-fs
```

Notebooks 4 and 5 need no snapshot: they read the stored records of the scaling campaign. Notebook 3 (TNG50-3, about a
minute) is the shortest way into the comparison of the spectra, and notebook 6 has its figures for slides. Rerunning the
scaling campaign itself: Running the scaling comparison, below.

## Installation

Needs Linux, git, conda and a C++ compiler with OpenMP (`gcc` 12 here): fake_spectra is built from source, and without
OpenMP its `setup.py` builds a single-threaded engine, with a warning. SkewerJAX-core lives next to this repository
(`../SkewerJAX-core`, the copy SkewerJAX-stats and SkewerJAX-convergence use too); fake_spectra is this repository's git
submodule `external/fake_spectra`, checked out at `bee01c8` (the head of upstream pull request #77, version 2.3.0), from
which `scripts/build_fake_spectra.sh` builds each version of `FS_VERSIONS` (`ff5844d` and `bee01c8`) into
`external/builds/fs_<commit>/`.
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
3. creates the conda environment `sjx-fs` from `environment.yml` (Python 3.11 and the validated versions; SkewerJAX-core
   and this repository editable). When the environment exists, it installs the two into it again instead;
4. builds fake_spectra at `ff5844d` and at `bee01c8` (`scripts/build_fake_spectra.sh`: each commit of the submodule,
   with the CLOUDY tables, into `external/builds/fs_<commit>/`, git-ignored, with a `BUILD.json` that records it); a
   fake_spectra installed into the environment itself by an earlier `install.sh` is removed, so that it is always one of
   the builds;
5. registers the notebooks' Jupyter kernel `sjx-fs`;
6. runs `tests/check.py` (below).

The same by hand, from the repository root:

```bash
git submodule update --init --recursive                                  # fake_spectra @ bee01c8, with its CLOUDY tables
git clone git@github.com:daniellopezcano/SkewerJAX-core.git ../SkewerJAX-core   # when not there already
conda env create -f environment.yml                                      # the environment sjx-fs
conda activate sjx-fs
bash scripts/build_fake_spectra.sh                                       # fake_spectra ff5844d and bee01c8, in external/builds/
python -m ipykernel install --user --name sjx-fs --display-name sjx-fs   # the notebooks' kernel
python tests/check.py
```

Without conda, in a Python 3.11 environment with the versions of `environment.yml`: `pip install -e ../SkewerJAX-core -e
".[dev,notebooks]"`, then `bash scripts/build_fake_spectra.sh`.

**Which fake_spectra.** `$SKEWERJAX_FS_VERSION` (`bee01c8` by default, or `ff5844d`): importing `skewerjax_fs` puts that
build first on `sys.path` (`versions.use_fake_spectra`), so every runner and notebook imports it, one version per process.
To run a notebook with the other one, start Jupyter with the variable set (`SKEWERJAX_FS_VERSION=ff5844d jupyter lab`).

**Which SkewerJAX-core.** The notebooks and step 3 of `tests/check.py` need a SkewerJAX-core with one matched mode per
version of fake_spectra (`skewerjax.simulations.modes.FAKE_SPECTRA`: `"matched"` and `"matched_v0"`), commit `b4484e2`
(2026-12-14) or later. With an older one, step 2 of `tests/check.py` says so, step 3 is skipped, and notebooks 1 to 3
and 6 stop at the new options (`chord_quadrature`, `tautail_metals`). The scaling records were measured with
`94c7c46`, against which `tests/check.py` compares the installed package code: a later commit is a warning, not a
failure (it changes the matched mode; SkewerJAX-core's changelog says the default mode, the one the campaign times, is
unchanged, but its times were not measured again). To measure new runs comparable with the stored ones, use `94c7c46`
(Redoing the scaling tests, below).

**Updating.** `git pull --recurse-submodules` (or `git pull` then `git submodule update --init --recursive`), then
`bash scripts/install.sh` again. The builds are made from commits, not linked to the submodule's checkout: a new
version of fake_spectra is an entry in `FS_VERSIONS` and one more build (`bash scripts/build_fake_spectra.sh <commit>`;
`--force` rebuilds).

## How to verify

```bash
python tests/check.py            # ~20 s with the data (a few seconds without): the installation, its versions, TNG50-4
python tests/check.py --strict   # the same, with a version difference counted as a failure
```

`tests/check.py` checks, in three steps (exit status 1 on a failure):

1. **install**: SkewerJAX-core, this package and fake_spectra (the build of `$SKEWERJAX_FS_VERSION`) import;
2. **versions**: the installed codes against those the stored results were measured with (`skewerjax_fs/versions.py`,
   `VALIDATED`): fake_spectra 2.3.0 built at `ff5844d` and at `bee01c8`, each linked to OpenMP; SkewerJAX-core at
   commit `94c7c46` (its package code: a later commit that changes only its docs, tests or notebooks passes) and with a
   matched mode per version of fake_spectra (`b4484e2` or later); Python 3.11 and the JAX, NumPy, SciPy, h5py, numba
   and ExoJAX of `environment.yml`. A difference is a **warning**: everything still runs, but its times, memory and
   spectra need not be those of `results/` and of the notebooks;
3. **TNG50-4**: 4 × 4 skewers along y through snapshot 25, Lyα and Si III on 3 km/s pixels, by fake_spectra and by
   SkewerJAX's stream route: the matched mode agrees with fake_spectra (rms ΔF < 1e-6 for each line) and the default
   mode gives a finite τ with 0.3 < ⟨F_Lyα⟩ < 0.99. fake_spectra runs at `$SKEWERJAX_FS_VERSION` and the matched mode
   is the one that follows it (`versions.matched_mode`: `"matched"` for `bee01c8`, `"matched_v0"` for `ff5844d`).
   Skipped (not failed) without the snapshot.

What the scaling runs need besides (a GPU, `taskset`, `fincore`, NVML, the five snapshots, a quiet machine) is checked
by `python scripts/run_scaling.py check` (Running the scaling comparison).

**Continuous integration.** On every push and pull request (`.github/workflows/ci.yml`), on a clean runner without data
or GPU: the pre-commit hooks on every file, and the installation exactly as above (`bash scripts/install.sh`, which ends
with `tests/check.py`; its TNG step skips). SkewerJAX-core is a private repository, which the workflow's own token
cannot read: give it a fine-grained personal access token with read access to the contents of SkewerJAX-core, as the
repository secret `SKEWERJAX_CORE_TOKEN` (Settings → Secrets and variables → Actions). Without it the installation job
is skipped with a warning. Locally: `pre-commit install` once, then the hooks run on every commit (`pre-commit run
--all-files`: ruff, nbstripout, file checks; the records of `results/` are skipped).

## Running the scaling comparison

```bash
python scripts/run_scaling.py plan --list            # the 126 runs of the campaign, their status, a rough time
python scripts/run_scaling.py check                  # what the runs need (GPU, taskset, fincore, data), the CPU sets, is the machine quiet?
python scripts/run_scaling.py smoke                  # a 2-minute test of the whole chain on TNG50-4 (logs/smoke/)
screen -dmS sjx python scripts/run_scaling.py run    # every pending run, in order, in the background
python scripts/run_scaling.py status                 # from any terminal: the run in progress, its stage, failures and why
python scripts/run_scaling.py run --sweeps A --lines lya     # a subset (--sweeps --sims --sides --axes --lines --cpus --setups --ids)
python scripts/run_scaling.py run --dry-run          # what would run, without running it
SKEWERJAX_FS_VERSION=ff5844d python scripts/run_scaling.py run --setups fake_spectra --logs logs/fs_ff5844d/scaling_v2
                                                     # fake_spectra measured with another version (its own records)
```

Every record of `results/` says `ok`, so `plan` lists nothing to run: `run` only measures what has no record (or a
failed one). The section below says how to measure again.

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
  `--out` (SkewerJAX's, default `results/scaling_v2/<id>.json`) and `--fs-out` (fake_spectra's, default
  `results/fs_<commit>/scaling_v2/<id>.json` for the version `$SKEWERJAX_FS_VERSION`); the launcher's `runs.log`, `status.md`, `status.json`,
  `current.json` (the run in progress, its stage and progress) and one log per run go to `--logs` (default
  `logs/scaling_v2/`, git-ignored). One launcher at a time (`launcher.lock`).
- **The same versions.** The launcher warns before it starts when the installed codes differ from those of
  `skewerjax_fs/versions.py` (`tests/check.py`, step 2): new runs would then not be comparable with the stored ones.

### Redoing the scaling tests

**What a comparable measurement needs.**

- **The machine.** The records are those of one machine: an i9-13900KF (8 performance cores with 2 threads each, 16
  efficiency cores: 32 threads), 125 GiB of memory, an RTX 3060 (12 GB), the snapshots on a local disk. Times from
  another machine are not comparable with them: measure every setup there, from scratch (below). The largest run
  (TNG50-2, $512^2$, Lyα + Si III) needs about 62 GB of memory with SkewerJAX and 10 GB with fake_spectra.
- **The data**: snapshot 25 of TNG50-4, TNG50-3, TNG50-2, TNG100-3 and TNG300-3 in `$SKEWERJAX_DATA` (`run_scaling.py
  check` lists what it finds). Nothing is written there: the cold page cache is made with `posix_fadvise`, no root.
- **The same codes.** fake_spectra: the builds of `external/builds/` (`bash scripts/build_fake_spectra.sh`).
  SkewerJAX-core: `94c7c46` for runs comparable with SkewerJAX's records. A checkout of that commit next to the one you
  work with, put first on the path of the launcher and of every worker it starts:

  ```bash
  git -C ../SkewerJAX-core worktree add ../SkewerJAX-core_94c7c46 94c7c46
  export PYTHONPATH=$(cd ../SkewerJAX-core_94c7c46 && pwd)
  python tests/check.py                              # step 2: "SkewerJAX-core at 94c7c46"
  ```

  (`tests/check.py` then also warns that this SkewerJAX-core has no matched mode for `bee01c8` and skips step 3: the
  scaling runs use the default mode only.)

  Every record stores the commits it ran with (`versions`), and the launcher warns before it starts when they are not
  those of `skewerjax_fs/versions.py`. fake_spectra's runs do not depend on SkewerJAX-core's version (it only reads the
  snapshot's header for them).
- **A quiet machine.** Nothing else running: the launcher waits until the machine is quiet before every run, and flags
  a run that something disturbed (`status`, notebook 5's section on the monitor).
- **Time.** The stored campaign took 5.1 h of SkewerJAX runs (CPU and GPU), 6.4 h of fake_spectra `bee01c8` runs and
  4.3 h of `ff5844d` runs, besides the waits between runs.

**The steps**, from the repository root with the environment active:

```bash
python tests/check.py                                  # the installation and its versions
python scripts/run_scaling.py check                    # the GPU, taskset, fincore, the data; the CPU sets; a quiet machine
python scripts/run_scaling.py smoke                    # the whole chain on TNG50-4 in 2 minutes (logs/smoke/, not results/)
screen -dmS sjx python scripts/run_scaling.py run      # the runs, in the background (next block for which ones)
python scripts/run_scaling.py status                   # at any time, from any terminal
```

The launcher stops with the terminal or the session that started it, so start it in `screen` or `tmux` (or with
`mkdir -p logs && setsid nohup python scripts/run_scaling.py run > logs/launcher.out 2>&1 &`). A run stopped half-way is recorded as
`interrupted` and measured again when the launcher is started again.

**Which runs.** A run that already has an `ok` record is not measured again, so:

- **every run, from scratch, in place** (on another machine, or with other codes): remove the records first. The stored
  ones stay in git (`git restore results/` brings them back), and the notebooks read the new ones from the same
  places.

  ```bash
  rm results/scaling_v2/*.json results/fs_bee01c8/scaling_v2/*.json
  screen -dmS sjx python scripts/run_scaling.py run
  ```

- **some runs**: remove their records, or select them, e.g. `run --sweeps C --lines lya_si3` or
  `run --ids 'TNG50-2_n0512_*'` after removing those records;
- **the runs the monitor flagged**: `run --redo-flagged`;
- **fake_spectra alone, one version** (its records are `results/fs_<commit>/scaling_v2/`; SkewerJAX's are shared by every
  version): `SKEWERJAX_FS_VERSION=ff5844d python scripts/run_scaling.py run --setups fake_spectra --logs
  logs/fs_ff5844d/scaling_v2` (remove that version's records first to measure it again);
- **a new version of fake_spectra**: add its commit to `FS_VERSIONS` in `skewerjax_fs/versions.py` (its full commit, its
  date, `fetch` when it is on no upstream branch, e.g. `refs/pull/<n>/head`, and `metal_tautail_factor`), then
  `bash scripts/build_fake_spectra.sh <commit>`, `SKEWERJAX_FS_VERSION=<commit> python tests/check.py`, and
  `SKEWERJAX_FS_VERSION=<commit> python scripts/run_scaling.py run --setups fake_spectra`. Its records go to
  `results/fs_<commit>/scaling_v2/`; notebooks 4 to 6 started with `SKEWERJAX_FS_VERSION=<commit>` show them against
  `FS_REFERENCE` (`ff5844d`).

**Afterwards**: notebooks 4 and 5 (and the figures of notebook 6) read the records; run them again. To look at the
records of a smoke test or of another folder of SkewerJAX's records, `SKEWERJAX_FS_RESULTS=<folder> jupyter lab`.

## Notebooks

Run from `notebooks/` with the kernel `sjx-fs`, one at a time (notebooks 1 to 3 and 6 use every core). Runtimes measured
headless on an i9-13900KF (32 threads).

| notebook | what it demonstrates | runtime | data |
|---|---|---:|---|
| `1_convergence_along_LoS` | one TNG50-2 skewer through the middle of the box: $\tau$ and $F$ of fake_spectra, the matched mode and the default on 6 nested pixel grids, each against its own finest grid and against fake_spectra; the default's pixels and path sampling varied apart | 10 min | TNG50-2 |
| `2_differences` | one TNG50-2 skewer at 0.1 km/s: the default (stream) mode against the matched mode (fake_spectra); every option alone from both ends, in four families (box conventions, constants, gas physics, algorithm); the chain from one mode to the other; the root causes | 2 min | TNG50-2 |
| `3_comparison` | one skewer at 0.1 km/s (TNG50-3; `SIM` sets it): SkewerJAX's default with fake_spectra's box conventions (`velocity_period`, `a_eff`, `hubble_flow`, `pixel_average`) against fake_spectra's top hat (its default on TNG) and its `kernel="voronoi"`, with `bee01c8` and `ff5844d` side by side. With `bee01c8` the Voronoi mode's Lyα column is 0.9993 of the default's (0.868 before, its 7/8 and its mass unit) and rms ΔF = 6.3e-5 with no correction (1.9e-3 once `ff5844d`'s normalisation was taken out); the top hat's column 1.009 (0.877). The Voronoi mode holds every gas cell in memory (22.5 GB on TNG50-3): TNG50-2 does not fit in 125 GB | 1.5 min | TNG50-3 |
| `4_scaling_test_mem` | the memory of every stage, host and GPU, of the runs of notebook 5: timelines, peaks per stage, scaling along the four sweeps, what SkewerJAX's memory is made of | 1 min | `results/scaling_v2/`, `results/fs_<commit>/scaling_v2/` (both versions) |
| `5_scaling_test_time` | the time of every stage of fake_spectra and of SkewerJAX's stream mode (CPU, GPU), for Lyα and for Lyα + Si III 1206, against the number of skewers, the resolution, the box size and the CPU set (sweeps A-D), the mean of the runs along x, y, z; the CPU time; what the second line costs; what SkewerJAX's time is made of; what the monitor saw | 1 min | `results/scaling_v2/`, `results/fs_<commit>/scaling_v2/` (both versions) |
| `6_presentation_figures` | seven figures for slides, each with one point: SkewerJAX on the GPU against fake_spectra in wall time (sweep A), the cost of a second line, the speed-up on every simulation (sweeps B, C), one TNG50-3 skewer against the top hat and the Voronoi mode, and the memory of an exact Voronoi calculation on TNG50-2 (each also with fake_spectra `ff5844d` drawn on it); then fake_spectra before and after its pull request #77: its time against the number of skewers, and Si III on the TNG50-3 skewer. Saved as PNG and PDF in `figures/presentation/fs_<commit>/` (git-ignored) | 1.5 min | `results/scaling_v2/`, `results/fs_<commit>/`, TNG50-4, TNG50-3 |

## Results

| folder | what |
|---|---|
| `results/scaling_v2/` | SkewerJAX's records of the second campaign, which notebooks 4 and 5 read (`scripts/run_scaling.py`): one JSON file per run, `<simulation>_n<n>_<axis>_<lines>_<cpus>_<setup>.json`: its configuration and status, the machine, the CPU set and the versions, the stages, the seconds spent compiling, the sampled timeline and the peaks, and `environment`: the check of the machine before the run and the monitor's summary and timeline during it |
| `results/fs_ff5844d/` | fake_spectra `ff5844d`: `scaling_v2/`, its 42 records of the second campaign (measured 2026-12-01/02, moved here unchanged on 2026-12-13), and the spectra of notebooks 1, 3 and 6 (`<notebook>_<simulation>.npz`, `versions.save_fs_result`: τ and `meta`, the commit and the versions) |
| `results/fs_bee01c8/` | fake_spectra `bee01c8`: the same, measured again on 2026-12-13 (`scaling_v2/`, 42 records) and computed again by the notebooks |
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
  scripts/            install.sh: the installation; build_fake_spectra.sh: the builds of fake_spectra;
                      run_scaling.py: launches the scaling runs and stores their records
  notebooks/          the notebooks 1-6 (outputs cleared; the table above); archive/fs_<commit>/: as executed with an earlier fake_spectra (git-ignored)
  results/            the records of the scaling runs and fake_spectra's results, per version (the table above)
  tests/              check.py: the installation, its versions, one TNG50-4 check
  figures/            written by notebook 6 (git-ignored)
  logs/               the scaling runs' logs and the launcher's status files (git-ignored)
  external/           fake_spectra: the git submodule (bee01c8); builds/fs_<commit>/: each version built (git-ignored)
  .github/workflows/  ci.yml: the hooks, the installation and check.py, on every push
  environment.yml     the conda environment sjx-fs;  pyproject.toml: the package and ruff
  .pre-commit-config.yaml   ruff, nbstripout and file checks before every commit (pre-commit install)
```

<!-- BEGIN tree -->
```
skewerjax_fs/                 # SkewerJAX-fake_spectra: SkewerJAX against fake_spectra, the reference code for …
├── campaign.py               # The scaling campaign of notebooks 4 and 5 (the second one, 2026-12): which runs …
├── dag.py                    # The pipeline of SkewerJAX-fake_spectra as data: SkewerJAX-core's specification …
├── measure.py                # The measurement tools of a run (``sweeps.run``) and of its launcher …
├── monitor.py                # The machine around a run: is it quiet before the run starts, and did anything else …
├── pixels.py                 # How the spectra converge with the pixels (notebook 1): fake_spectra on several …
├── plotting.py               # The figures of the notebooks, in the style of SkewerJAX-core …
├── report.py                 # The tables of notebooks 4 and 5, as Markdown, from the rows of ``campaign.rows`` …
├── sweeps.py                 # The speed and memory of SkewerJAX's stream mode against fake_spectra (notebooks 4 …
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
| `SKEWERJAX_FS_VERSION` | `bee01c8` | the version of fake_spectra (`ff5844d` or `bee01c8`, `versions.FS_VERSIONS`) every runner, notebook and `tests/check.py` imports, and the folders its results go to (`results/fs_<commit>/`) |
| `SKEWERJAX_FS_RESULTS` | `../results/scaling_v2` | SkewerJAX's records that notebooks 4, 5 and 6 read (e.g. `logs/smoke/results` to look at a smoke test); fake_spectra's come from `results/fs_<commit>/scaling_v2/` |

The TNG snapshots come from the IllustrisTNG public data release (https://www.tng-project.org/data/).

## Provenance

Version 0.1.0 starts this repository from SkewerJAX at commit `92a5196` (2026-11-23): its `comparison` subpackage, the
figures of its notebooks 12–16 and those notebooks. They have since been rewritten for SkewerJAX-core's stream route
as notebooks 1, 2, 4 and 5 (notebook 3 was added later), and the code that only the earlier notebooks used has been
removed (CHANGELOG.md).

## License

MIT (LICENSE). fake_spectra (MIT, © Simeon Bird) is a git submodule: a reference to its upstream repository, fetched
from there by the installation, not distributed here.
