#!/usr/bin/env python
"""The check of an installation of SkewerJAX-fake_spectra (about 20 s with the data, a few seconds without; exit status 1
on a failure). ``scripts/install.sh`` ends with it, and so does the continuous integration (without data):

1. **install**: SkewerJAX-core, this package and fake_spectra (the build of ``versions.FS_VERSION``,
   ``$SKEWERJAX_FS_VERSION``, default ``bee01c8``) import;
2. **versions**: the installed codes against those the stored results were measured with (``skewerjax_fs.versions``:
   fake_spectra 2.3.0 built at ``ff5844d`` and at ``bee01c8``, each with OpenMP; SkewerJAX-core ``94c7c46``, and a
   SkewerJAX-core with a matched mode per version of fake_spectra for the notebooks; the packages of
   ``environment.yml``). A difference is a **warning**, not a failure (``--strict``: a failure): everything runs, but
   its times, memory and spectra need not be those of ``results/`` and of the notebooks. A version of fake_spectra that
   is not built fails only when it is ``FS_VERSION``;
3. **TNG50-4**: 4 x 4 skewers along y through snapshot 25, Lya and Si III 1206 on 3 km/s pixels, by fake_spectra and by
   SkewerJAX's stream route: the matched mode (every option at fake_spectra's value; ``versions.matched_mode``:
   "matched" for ``bee01c8``, "matched_v0" for ``ff5844d``) agrees with fake_spectra (rms dF < 1e-6 for each line), and
   the default mode gives a finite tau with 0.3 < <F_Lya> < 0.99. Skipped (not failed) without the snapshot in
   ``$SKEWERJAX_DATA``.

What the scaling runs need besides (the GPU, ``taskset``, ``fincore``, NVML, the snapshots, a quiet machine) is checked
by ``python scripts/run_scaling.py check``.

    python tests/check.py
    python tests/check.py --strict                       # version differences fail too
    SKEWERJAX_FS_VERSION=ff5844d python tests/check.py   # the other version of fake_spectra
"""

import importlib
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))  # fake_spectra's OpenMP threads
MODULES = (
    "skewerjax",
    "skewerjax.simulations.stream",
    "skewerjax_fs",
    "skewerjax_fs.sweeps",
    "skewerjax_fs.campaign",
    "skewerjax_fs.monitor",
    "skewerjax_fs.measure",
    "skewerjax_fs.versions",
    "skewerjax_fs.pixels",
    "skewerjax_fs.switches",
    "skewerjax_fs.plotting",
    "skewerjax_fs.report",
)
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
        from skewerjax_fs import versions as V

        V.spectra_class()
        import fake_spectra

        say("ok", f"fake_spectra {V.FS_VERSION} (FS_VERSION), from {fake_spectra.__file__}")
        have_fs = True
    except Exception as e:  # noqa: BLE001
        say("fail", f"fake_spectra: {type(e).__name__}: {e} (README: Installation; bash scripts/install.sh)")
        have_fs, ok = False, False
    return ok, have_fs


def check_versions(strict: bool) -> bool:
    from skewerjax_fs import versions as V

    rows = V.compare()
    for level, text in rows:
        say(level, text)
    bad = {"missing"} | ({"warn"} if strict else set())
    return not any(level in bad for level, _ in rows)


def check_tng(have_fs: bool) -> bool:
    from skewerjax.utils.paths import DATA_DIR

    from skewerjax_fs import versions as V

    if not (DATA_DIR / "TNG50-4" / "snapdir_025").is_dir():
        say("skip", f"no TNG50-4 snapshot 25 in {DATA_DIR} ($SKEWERJAX_DATA)")
        return True
    mode = V.matched_mode(V.FS_VERSION)
    if mode is None:
        say("skip", f"no mode of SkewerJAX-core reproduces fake_spectra {V.FS_VERSION} (needs {V.CORE_MATCHED_MODES} or later)")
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
    store, _ = st.stream_cells(reader, paths, tile_of, list(lines.species_keys), {m: S.mode_cells(m) for m in (mode, "default")})
    tau = {}
    for m in (mode, "default"):
        M = S.mode_options(m, n, AH * L / n, H)
        use = SnapshotFrame(H.a, AH, path_length=np.full(X.size, L)) if M["frame"] == "snapshot" else frame
        taus, _ = st.tiles_optical_depth(store, M["config"], paths, tile_of, use, v, lines, pieces=M["pieces"], **M["tau"])
        tau[m] = np.asarray(taus["tau"], dtype=np.float64)
    dF = np.exp(-tau[mode]) - np.exp(-np.asarray(tau_fs, dtype=np.float64))
    rms = np.sqrt(np.mean(dF**2, axis=(1, 2)))
    F_lya = float(np.mean(np.exp(-tau["default"][0])))
    print(
        f"TNG50-4, 16 skewers, {n} pixels, in {time.perf_counter() - t0:.0f} s: {mode} against fake_spectra {V.FS_VERSION} "
        + ", ".join(f"{ln} rms dF {r:.1e} (max {np.abs(dF[j]).max():.1e})" for j, (ln, r) in enumerate(zip(LINE_IDS, rms)))
        + f"; default <F_Lya> = {F_lya:.3f}"
    )
    checks = {
        f"TNG50-4: the {mode} mode against fake_spectra {V.FS_VERSION}, {ln}: rms dF < 1e-6": bool(r < 1e-6)
        for ln, r in zip(LINE_IDS, rms)
    }
    checks["TNG50-4: the default mode, finite tau and 0.3 < <F_Lya> < 0.99"] = bool(
        np.isfinite(tau["default"]).all() and 0.3 < F_lya < 0.99
    )
    for k, good in checks.items():
        say("ok" if good else "fail", k)
    return all(checks.values())


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    strict = "--strict" in args
    print("1. install")
    ok, have_fs = check_install()
    print("2. versions (against the stored results)")
    ok = check_versions(strict) and ok
    from skewerjax_fs.versions import FS_VERSION, matched_mode

    print(f"3. TNG50-4: fake_spectra {FS_VERSION} and SkewerJAX on the same skewers (its mode: {matched_mode(FS_VERSION)})")
    if ok:
        ok = check_tng(have_fs)
    else:
        say("skip", "after a failure above")
    print("check: PASS" if ok else "check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
