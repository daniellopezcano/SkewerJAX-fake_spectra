#!/usr/bin/env python
"""The check of an installation of SkewerJAX-fake_spectra (about 20 s with the data; exit status 1 on a failure):

1. **install**: SkewerJAX-core, fake_spectra and this package import; fake_spectra's C engine is built with OpenMP;
   what the scaling runs use besides: NVML (the GPU's memory), ``fincore`` (the page cache), a GPU visible to JAX (the
   ``skewerjax_gpu`` runs only) and the snapshots in ``$SKEWERJAX_DATA``, reported;
2. **versions**: the installed codes against those the stored results were measured with (``skewerjax_fs.versions``:
   fake_spectra 2.3.0 at ``ff5844d``, SkewerJAX-core at ``89e8624``, the packages of ``environment.yml``). A difference
   is a **warning**, not a failure (``--strict``: a failure): everything runs, but its times, memory and spectra need not
   be those of ``results/`` and of the notebooks;
3. **TNG**: 4 x 4 skewers along y through TNG50-4 snapshot 25, Lya and Si III 1206 on 3 km/s pixels, by fake_spectra and
   by SkewerJAX's stream route: the matched mode (every option at fake_spectra's value) agrees with fake_spectra (rms
   dF < 1e-6 for each line), and the default mode gives a finite tau with 0.3 < <F_Lya> < 0.99. Skipped (not failed)
   without the snapshot in ``$SKEWERJAX_DATA`` or without fake_spectra.

    python tests/check.py
    python tests/check.py --strict      # version differences fail too
"""

import importlib
import os
import shutil
import subprocess
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))  # fake_spectra's OpenMP threads
MODULES = (
    "skewerjax",
    "skewerjax.simulations.stream",
    "skewerjax_fs",
    "skewerjax_fs.sweeps",
    "skewerjax_fs.measure",
    "skewerjax_fs.versions",
    "skewerjax_fs.pixels",
    "skewerjax_fs.switches",
    "skewerjax_fs.plotting",
)
SIMULATIONS = ("TNG50-4", "TNG50-3", "TNG50-2")  # the scaling runs' (skewerjax_fs.sweeps.SIMULATIONS)
TAG = {"ok": "[OK]  ", "warn": "[WARN]", "missing": "[FAIL]", "fail": "[FAIL]", "skip": "[skip]", "info": "[info]"}


def say(level: str, text: str) -> None:
    print(f"{TAG[level]} {text}")


def check_install() -> tuple:
    """(every import ok, fake_spectra importable)."""
    ok = True
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
            say("ok", f"{name} {getattr(mod, '__version__', '')}".rstrip())
        except Exception as e:  # noqa: BLE001
            say("fail", f"{name}: {type(e).__name__}: {e}")
            ok = False
    try:
        importlib.import_module("fake_spectra.spectra")
        say("ok", "fake_spectra.spectra")
        have_fs = True
    except Exception as e:  # noqa: BLE001
        say("fail", f"fake_spectra: {type(e).__name__}: {e} (README: Installation; bash scripts/install.sh)")
        have_fs, ok = False, False
    return ok, have_fs


def report_machine() -> None:
    """What the scaling runs use besides the codes (reported, never a failure)."""
    try:
        import pynvml  # noqa: F401

        say("ok", "nvidia-ml-py (NVML): the GPU runs record their device memory")
    except ImportError:
        say("warn", "nvidia-ml-py missing: the GPU runs record no device memory (pip install nvidia-ml-py)")
    if shutil.which("fincore"):
        say("ok", "fincore (util-linux): each record stores how much of the snapshot was in the page cache")
    else:
        say("warn", "no fincore: the records' cache_fraction is NaN (the eviction itself still runs)")
    from skewerjax_fs.measure import worker_env

    probe = "import jax; print(sum(d.platform == 'gpu' for d in jax.devices()))"
    try:
        p = subprocess.run([sys.executable, "-c", probe], env=worker_env("cuda,cpu"), capture_output=True, text=True, timeout=180)
        n_gpu = int(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else 0
    except (OSError, subprocess.SubprocessError, ValueError):
        n_gpu = 0
    if n_gpu:
        say("ok", f"JAX sees {n_gpu} GPU(s) (JAX_PLATFORMS=cuda,cpu): the skewerjax_gpu runs can run")
    else:
        say("info", "JAX sees no GPU (JAX_PLATFORMS=cuda,cpu): only the fake_spectra and skewerjax_cpu runs can run")
    from skewerjax.utils.paths import DATA_DIR

    have = [s for s in SIMULATIONS if (DATA_DIR / s / "snapdir_025").is_dir()]
    say(
        "ok" if len(have) == len(SIMULATIONS) else "info",
        f"snapshot 25 in {DATA_DIR}: {', '.join(have) or 'none'} (the runs use {', '.join(SIMULATIONS)})",
    )


def check_versions(strict: bool) -> bool:
    from skewerjax_fs import versions as V

    rows = V.compare()
    for level, text in rows:
        say(level, text)
    for (fs, sj, dirty), k in sorted(V.recorded_versions().items(), key=lambda x: -x[1]):
        note = f" with uncommitted changes (= {V.VALIDATED['skewerjax']['commit'][:7]}, versions.py)" if dirty else ""
        say("info", f"results/scaling: {k} runs measured with fake_spectra {str(fs)[:7]} and SkewerJAX-core {str(sj)[:7]}{note}")
    bad = {"missing"} | ({"warn"} if strict else set())
    return not any(level in bad for level, _ in rows)


def check_tng(have_fs: bool) -> bool:
    from skewerjax.utils.paths import DATA_DIR

    if not (DATA_DIR / "TNG50-4" / "snapdir_025").is_dir():
        say("skip", f"no TNG50-4 snapshot 25 in {DATA_DIR} ($SKEWERJAX_DATA)")
        return True
    if not have_fs:
        say("skip", "the TNG50-4 check needs fake_spectra")
        return True
    import numpy as np
    from skewerjax.core import LineBundle
    from skewerjax.core.absorbers import SnapshotFrame
    from skewerjax.simulations import ArepoHDF5Reader
    from skewerjax.simulations import modes as S
    from skewerjax.simulations import stream as st

    from skewerjax_fs import pixels as px
    from skewerjax_fs.sweeps import LINE_IDS, RES_KMS, SNAP

    t0 = time.perf_counter()
    base = DATA_DIR / "TNG50-4"
    reader = ArepoHDF5Reader(base, SNAP)
    H = reader.header
    L, AH = H.box_cMpc, H.velfac_kms_per_cMpc
    n = int(AH * L / RES_KMS)  # fake_spectra's pixels: [j, j + 1) v_max / n
    v = (np.arange(n) + 0.5) * AH * L / n
    X, Z = S.nested_grid(4, L)  # 16 skewers along y
    lines = LineBundle(list(LINE_IDS), ref_line_id=LINE_IDS[0])
    tau_fs = px.run_fake_spectra_grids(base, X, Z, H, [n])[0][n]  # (2, 16, n)
    paths, frame = st.box_skewers(np.column_stack([X, np.zeros_like(X), Z]), S.AXIS, L, H.cosmology(), H.a)
    tile_of = st.tile_skewers(paths, 1024)
    store, _ = st.stream_cells(
        reader, paths, tile_of, list(lines.species_keys), {"default": S.DEFAULT_CELLS, "matched": S.MATCHED_CELLS}
    )
    tau = {}
    for mode in ("matched", "default"):
        M = S.mode_options(mode, n, AH * L / n, H)
        use = SnapshotFrame(H.a, AH, path_length=np.full(X.size, L)) if M["frame"] == "snapshot" else frame
        taus, _ = st.tiles_optical_depth(store, M["config"], paths, tile_of, use, v, lines, pieces=M["pieces"], **M["tau"])
        tau[mode] = np.asarray(taus["tau"], dtype=np.float64)
    dF = np.exp(-tau["matched"]) - np.exp(-np.asarray(tau_fs, dtype=np.float64))
    rms = np.sqrt(np.mean(dF**2, axis=(1, 2)))
    F_lya = float(np.mean(np.exp(-tau["default"][0])))
    print(
        f"TNG50-4, 16 skewers, {n} pixels, in {time.perf_counter() - t0:.0f} s: matched against fake_spectra "
        + ", ".join(f"{ln} rms dF {r:.1e} (max {np.abs(dF[j]).max():.1e})" for j, (ln, r) in enumerate(zip(LINE_IDS, rms)))
        + f"; default <F_Lya> = {F_lya:.3f}"
    )
    checks = {
        f"TNG50-4: the matched mode against fake_spectra, {ln}: rms dF < 1e-6": bool(r < 1e-6) for ln, r in zip(LINE_IDS, rms)
    }
    checks["TNG50-4: the default mode, finite tau and 0.3 < <F_Lya> < 0.99"] = bool(
        np.isfinite(tau["default"]).all() and 0.3 < F_lya < 0.99
    )
    for k, good in checks.items():
        say("ok" if good else "fail", k)
    return all(checks.values())


def main(argv=None) -> int:
    strict = "--strict" in (sys.argv[1:] if argv is None else argv)
    print("1. install")
    ok, have_fs = check_install()
    if ok:
        report_machine()
    print("2. versions (against the stored results)")
    ok = check_versions(strict) and ok
    print("3. TNG50-4: fake_spectra and SkewerJAX on the same skewers")
    if ok:
        ok = check_tng(have_fs)
    else:
        say("skip", "after a failure above")
    print("check: PASS" if ok else "check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
