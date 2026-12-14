"""The versions of the two codes and of their dependencies that the stored results were measured with (``VALIDATED``),
how the installed ones compare (``compare``: ``tests/check.py`` reports it, ``scripts/run_scaling.py`` warns before it
measures), and **which fake_spectra** this repository runs (``FS_VERSION``).

**fake_spectra's versions.** Two commits of upstream fake_spectra are compared (``FS_VERSIONS``):

* ``ff5844d`` (2026-09-17, upstream master, version 2.3.0): every result of this repository until 2026-12-13;
* ``bee01c8`` (2026-12-12, the head of upstream pull request #77, also 2.3.0): the top hat and Voronoi kernels keep the
  whole column in tau (``ff5844d``: 7/8 of it), the atomic masses are right (``ff5844d`` used the proton mass as the
  atomic mass unit: number densities, columns and tau 0.73 % low, thermal widths 0.36 % low), the number of samples
  across each particle follows its thermal width (8 to 256 intervals; ``ff5844d``: always 8), metal lines stop each
  particle at ``tautail / 1000``, and the self-shielding fit is given the hydrogen density.

``FS_VERSION`` is the one this process runs: ``$SKEWERJAX_FS_VERSION``, default ``FS_DEFAULT`` (``bee01c8``). Each
version is built apart, in ``external/builds/fs_<commit>/`` (``scripts/build_fake_spectra.sh``, git-ignored), and
``use_fake_spectra`` puts the build of ``FS_VERSION`` first on ``sys.path``; importing ``skewerjax_fs`` does it, so that
every runner and notebook gets that version as long as it imports ``skewerjax_fs`` before fake_spectra (one version per
process: ``spectra_class`` checks it). The results of each version go to their own folders (``fs_folder``:
``results/fs_<commit>/``, ``figures/.../fs_<commit>/``, with ``save_fs_result`` and ``load_fs_result`` for the spectra
the notebooks compute), each with the commit it was computed with; ``FS_REFERENCE`` (``ff5844d``) is the version the
notebooks compare the current one with.

**SkewerJAX's matched mode per version** (``matched_mode``): SkewerJAX-core has one matched mode per version of
fake_spectra (``skewerjax.simulations.modes.FAKE_SPECTRA``): "matched" follows ``bee01c8``, "matched_v0" follows
2aebe44, whose options are also those of ``ff5844d`` (from 2aebe44 to ``ff5844d`` fake_spectra moved to float64 and
changed its neighbour search, none of the options; PR #77 changed six). Every comparison of a matched mode with
fake_spectra takes the mode of that fake_spectra's version.

Every record holds the versions of its own run (``code_versions``: fake_spectra's version, the build it was imported
from and its commit, SkewerJAX-core's version and commit; ``measure.machine_metadata``: the other packages).
``VALIDATED`` is the installation of the second campaign (SkewerJAX's records in ``results/scaling_v2/``, fake_spectra's
in ``results/fs_<commit>/scaling_v2/``, notebooks 4 and 5): SkewerJAX-core ``94c7c46`` (2026-11-29). The first campaign
(``results/scaling/`` until 2026-12-01, now in git history at ``a2fd60c``; 2026-11-28/29) ran fake_spectra ``ff5844d``
and SkewerJAX-core ``e259fc9`` with uncommitted changes, which are commit ``89e8624``; ``94c7c46`` differs from it in one
figure function only (``skewerjax.utils.plotting``, a Matplotlib 3.11 fix), not in anything a run computes. A different
installation still runs, but its times, memory and spectra need not be those of the notebooks: ``compare`` says what
differs.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAKE_SPECTRA_CLONE = REPO / "external" / "fake_spectra"
FS_BUILDS = REPO / "external" / "builds"  # one build per version: fs_<commit>/ (scripts/build_fake_spectra.sh)
FS_VERSIONS = {
    "ff5844d": dict(
        commit="ff5844d6fabcbae1b53550428075343ce3c78d04",
        date="2026-09-17",
        metal_tautail_factor=1.0,
        about="upstream master, version 2.3.0: every result of this repository until 2026-12-13",
    ),
    "bee01c8": dict(
        commit="bee01c8c547c9c7b98ef53e7e4acc95bd5f06a74",
        date="2026-12-12",
        fetch="refs/pull/77/head",  # not on a branch yet: the head of the pull request
        metal_tautail_factor=1e-3,
        about="upstream pull request #77 (version 2.3.0): the whole column in tau for the top hat and Voronoi kernels, "
        "the atomic masses, the samples across a particle from its thermal width, tautail / 1000 for metal lines, "
        "the self-shielding fit at the hydrogen density",
    ),
}
"""The versions of fake_spectra this repository compares: short commit -> its full commit, date, where to fetch it from
when the clone lacks it, the factor of ``tautail`` for metal lines, and what it is."""
FS_DEFAULT = "bee01c8"  # the version this repository uses
FS_REFERENCE = "ff5844d"  # the version the notebooks compare it with (that of every earlier result)
FS_VERSION = os.environ.get("SKEWERJAX_FS_VERSION", FS_DEFAULT)
"""The fake_spectra of this process: ``$SKEWERJAX_FS_VERSION`` (a key of ``FS_VERSIONS``), default ``FS_DEFAULT``."""
if FS_VERSION not in FS_VERSIONS:
    raise ValueError(f"SKEWERJAX_FS_VERSION={FS_VERSION!r} is not one of {tuple(FS_VERSIONS)} (skewerjax_fs/versions.py)")
VALIDATED = dict(
    fake_spectra={k: dict(version="2.3.0", commit=v["commit"]) for k, v in FS_VERSIONS.items()},
    skewerjax=dict(version="0.1.0", commit="94c7c46c09ec6405e0c38606069cb11ba79ce6c8"),  # SkewerJAX-core, 2026-11-29
    python="3.11",
    packages={  # environment.yml
        "jax": "0.6.2",
        "jaxlib": "0.6.2",
        "jax-cuda12-plugin": "0.6.2",
        "numpy": "1.26.4",
        "scipy": "1.16.3",
        "h5py": "3.15.1",
        "numba": "0.68.1",
        "exojax": "2.2.2",
    },
)
"""The versions of the second campaign (SkewerJAX: ``results/scaling_v2/``; fake_spectra: ``results/fs_<commit>/scaling_v2/``,
one per version of ``FS_VERSIONS``), 2026-12; the first (``results/scaling/``) ran SkewerJAX-core ``89e8624`` (the same
computation)."""
CORE_MATCHED_MODES = "b4484e2"
"""The first commit of SkewerJAX-core with one matched mode per version of fake_spectra (``modes.FAKE_SPECTRA``,
2026-12-14), which the notebooks and step 3 of ``tests/check.py`` need; ``compare`` warns when the installed one has none."""


# --------------------------------------------------------------------------- which fake_spectra, and where its results go
def matched_mode(version: str | None = None) -> str | None:
    """The mode of SkewerJAX-core that reproduces fake_spectra ``version`` (default ``FS_VERSION``): "matched" for
    ``bee01c8``, "matched_v0" for ``ff5844d`` (2aebe44's options; module docstring), None when no mode does."""
    from skewerjax.simulations import modes as S

    follows = {v: m for m, v in getattr(S, "FAKE_SPECTRA", {"matched": "2aebe44"}).items()}
    if "2aebe44" in follows:
        follows.setdefault("ff5844d", follows["2aebe44"])
    return follows.get(version or FS_VERSION)


def fs_build(version: str | None = None) -> Path:
    """The folder of the build of ``version`` (default ``FS_VERSION``): ``external/builds/fs_<commit>/``."""
    return FS_BUILDS / f"fs_{version or FS_VERSION}"


def build_info(version: str | None = None) -> dict | None:
    """The ``BUILD.json`` of a build (commit, date, compiler, OpenMP), None when it is not built."""
    p = fs_build(version) / "BUILD.json"
    return json.loads(p.read_text()) if p.is_file() else None


def use_fake_spectra(version: str | None = None, *, strict: bool = True) -> str | None:
    """Put the build of ``version`` (default ``FS_VERSION``) first on ``sys.path``, so that ``import fake_spectra`` gets
    it; returns the version, or None when it is not built and ``strict`` is False (importing ``skewerjax_fs`` calls it
    so). A process runs one version: when fake_spectra is imported already, from another place, this raises."""
    v = version or FS_VERSION
    if v not in FS_VERSIONS:
        raise ValueError(f"{v!r} is not one of {tuple(FS_VERSIONS)}")
    build = fs_build(v)
    mod = sys.modules.get("fake_spectra")
    if mod is not None:
        where = Path(mod.__file__).resolve().parents[1]
        if where != build.resolve():
            raise RuntimeError(
                f"fake_spectra is imported already, from {where}, not from the build of {v} ({build}): one version per "
                "process; set SKEWERJAX_FS_VERSION and import skewerjax_fs before anything imports fake_spectra."
            )
        return v
    if not (build / "BUILD.json").is_file():
        if strict:
            raise FileNotFoundError(f"fake_spectra {v} is not built in {build}: bash scripts/build_fake_spectra.sh {v}")
        return None
    path = str(build)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    importlib.invalidate_caches()
    return v


def spectra_class(version: str | None = None):
    """fake_spectra's ``Spectra``, from the build of ``version`` (default ``FS_VERSION``), checked: every place this
    repository runs fake_spectra gets it from here."""
    v = use_fake_spectra(version)
    from fake_spectra.spectra import Spectra

    where = Path(sys.modules["fake_spectra"].__file__).resolve().parents[1]
    if where != fs_build(v).resolve():
        raise RuntimeError(f"fake_spectra was imported from {where}, not from the build of {v}")
    return Spectra


def fs_env(version: str | None = None, env: dict | None = None) -> dict:
    """The environment of a child process that runs ``version`` of fake_spectra (default ``FS_VERSION``)."""
    out = dict(os.environ if env is None else env)
    out["SKEWERJAX_FS_VERSION"] = version or FS_VERSION
    return out


def fs_folder(kind: str, version: str | None = None) -> Path:
    """Where the results of ``version`` (default ``FS_VERSION``) go: ``<kind>/fs_<commit>/`` for ``kind`` "results"
    (records and spectra) or a figures folder relative to the repository (e.g. "figures/presentation")."""
    return REPO / kind / f"fs_{version or FS_VERSION}"


def fs_metadata(version: str | None = None) -> dict:
    """What every stored fake_spectra result carries: the version, its commit and its build."""
    v = version or FS_VERSION
    return dict(version=v, commit=FS_VERSIONS[v]["commit"], build=build_info(v), fake_spectra_file=_imported_file())


def save_fs_result(name: str, version: str | None = None, **arrays) -> Path:
    """Save the arrays of a fake_spectra result of a notebook to ``results/fs_<commit>/<name>.npz``, with
    ``meta`` (JSON: ``fs_metadata`` and ``code_versions``). Returns the path."""
    v = version or FS_VERSION
    if v != FS_VERSION:
        raise ValueError(f"this process runs fake_spectra {FS_VERSION}: it cannot save results of {v}")
    path = fs_folder("results", v) / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(fs_metadata(v), versions=code_versions())
    import numpy as np

    np.savez(path, meta=np.array(json.dumps(meta, default=str)), **arrays)
    return path


def load_fs_result(name: str, version: str = FS_REFERENCE) -> dict | None:
    """The arrays of a stored result (``save_fs_result``) of ``version`` (default ``FS_REFERENCE``), ``meta`` parsed;
    None when it is not there. Never the version this process runs: that one is computed, not read back."""
    if version == FS_VERSION:
        raise ValueError(f"fake_spectra {version} is the version of this process: compute it, do not read it back")
    path = fs_folder("results", version) / f"{name}.npz"
    if not path.is_file():
        return None
    import numpy as np

    with np.load(path) as d:
        out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(out["meta"]))
    if out["meta"].get("commit") != FS_VERSIONS[version]["commit"]:
        raise RuntimeError(f"{path} holds fake_spectra {out['meta'].get('commit')}, not {version}")
    return out


def _imported_file() -> str | None:
    mod = sys.modules.get("fake_spectra")
    return str(Path(mod.__file__).parent) if mod is not None else None


def _git(path) -> dict:
    """The commit of the git repository at ``path`` and whether it has uncommitted changes (None for both when ``path``
    is not the root of a checkout: an uninitialised submodule would otherwise give this repository's commit)."""
    if not (Path(path) / ".git").exists():
        return dict(commit=None, dirty=None)
    try:
        sha = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
        return dict(commit=sha or None, dirty=bool(dirty) if sha else None)
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, dirty=None)


def _version(name: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def code_versions() -> dict:
    """The versions of both codes, as each record stores them: fake_spectra (installed version, the folder it was
    imported from, its version of ``FS_VERSIONS`` and the commit its build was made from, ``BUILD.json``) and
    SkewerJAX-core (version, folder and commit)."""
    import skewerjax

    spectra_class()  # fake_spectra of FS_VERSION, from its build
    import fake_spectra

    core = Path(skewerjax.__file__).resolve().parents[1]
    build = Path(fake_spectra.__file__).resolve().parents[1]
    info = json.loads((build / "BUILD.json").read_text())
    return dict(
        fake_spectra=dict(
            version=_version("fake_spectra"),
            file=str(Path(fake_spectra.__file__).parent),
            fs_version=info["version"],
            build=str(build),
            built=info.get("built"),
            commit=info["commit"],
            dirty=False,  # a build is made from the commit itself (git archive)
        ),
        skewerjax=dict(version=_version("skewerjax"), path=str(core), **_git(core)),
        skewerjax_fs=dict(version=_version("skewerjax_fs"), path=str(REPO)),
    )


def fake_spectra_openmp(version: str | None = None) -> bool | None:
    """Whether the C engine of the build of ``version`` (default ``FS_VERSION``) is linked to an OpenMP runtime
    (``ldd``; None when it cannot be told). Without OpenMP its ``setup.py`` builds a single-threaded engine, whose times
    are not those of the records."""
    libs = sorted((fs_build(version) / "fake_spectra").glob("_spectra_priv*.so"))
    if not libs:
        return None
    try:
        out = subprocess.run(["ldd", str(libs[0])], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return any(k in out for k in ("libgomp", "libomp", "libiomp"))


def _core_matches(path: Path, commit: str) -> tuple:
    """(level, text): whether the package code of SkewerJAX-core at ``path`` (its working tree) is that of ``commit``."""
    here = _git(path)
    if here["commit"] is None:
        return "warn", f"SkewerJAX-core at {path} is not a git checkout: its code cannot be compared with {commit[:7]}"
    if here["commit"] == commit and not here["dirty"]:
        return "ok", f"SkewerJAX-core at {commit[:7]}"
    try:
        p = subprocess.run(
            ["git", "-C", str(path), "diff", "--stat", commit, "--", "skewerjax", "pyproject.toml"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return "warn", f"SkewerJAX-core: git diff failed ({e})"
    if p.returncode != 0:
        return (
            "warn",
            f"SkewerJAX-core at {here['commit'][:7]}: the validated commit {commit[:7]} is not in that clone (git fetch)",
        )
    at = f"{here['commit'][:7]}{' with uncommitted changes' if here['dirty'] else ''}"
    if not p.stdout.strip():
        return "ok", f"SkewerJAX-core at {at}: the same package code as {commit[:7]} (only docs, tests or notebooks differ)"
    return (
        "warn",
        f"SkewerJAX-core at {at}: its package code differs from {commit[:7]} ({p.stdout.strip().splitlines()[-1].strip()})",
    )


def compare() -> list:
    """The installed versions against ``VALIDATED``: [(level, text)], level "ok" or "warn" (a difference: the results
    of this installation need not be those of the records) or "missing" (a code is not installed)."""
    import platform

    out = []
    v = VALIDATED
    for k in FS_VERSIONS:
        info = build_info(k)
        tag = " (this process: FS_VERSION)" if k == FS_VERSION else ""
        if info is None:
            out.append(
                (
                    "missing" if k == FS_VERSION else "warn",
                    f"fake_spectra {k} is not built (bash scripts/build_fake_spectra.sh {k}){tag}",
                )
            )
            continue
        want = v["fake_spectra"][k]["commit"]
        out.append(
            (
                "ok" if info["commit"] == want else "warn",
                f"fake_spectra {k} built in {fs_build(k).relative_to(REPO)} from {info['commit'][:7]} on {info.get('built')}{tag}",
            )
        )
        omp = fake_spectra_openmp(k)
        if omp is False:
            out.append(
                (
                    "warn",
                    f"fake_spectra {k}: its C engine is not linked to OpenMP: single-threaded, its times are not the records'",
                )
            )
    g = _git(FAKE_SPECTRA_CLONE)
    if g["commit"] is None:
        out.append(
            ("warn", f"no git checkout at {FAKE_SPECTRA_CLONE} (git submodule update --init --recursive): nothing to build from")
        )
    else:
        out.append(("ok", f"external/fake_spectra (the sources of the builds) at {g['commit'][:7]}"))
    sj = _version("skewerjax")
    if sj is None:
        out.append(("missing", "skewerjax (SkewerJAX-core) is not installed (README: Installation)"))
    else:
        import importlib.util

        core = Path(importlib.util.find_spec("skewerjax").origin).resolve().parents[1]
        out.append(
            (
                "ok" if sj == v["skewerjax"]["version"] else "warn",
                f"skewerjax {sj} installed (validated: {v['skewerjax']['version']})",
            )
        )
        out.append(_core_matches(core, v["skewerjax"]["commit"]))
        no_mode = [k for k in FS_VERSIONS if matched_mode(k) is None]
        if no_mode:
            out.append(
                (
                    "warn",
                    f"SkewerJAX-core has no matched mode for fake_spectra {', '.join(no_mode)} (modes.FAKE_SPECTRA): notebooks 1-3 "
                    f"and 6 and step 3 of tests/check.py need SkewerJAX-core {CORE_MATCHED_MODES} or later (README: Which SkewerJAX-core)",
                )
            )
    py = ".".join(platform.python_version_tuple()[:2])
    out.append(("ok" if py == v["python"] else "warn", f"Python {platform.python_version()} (validated: {v['python']})"))
    diff = {k: (_version(k), want) for k, want in v["packages"].items() if _version(k) != want}
    if diff:
        out.append(
            (
                "warn",
                "packages differing from environment.yml: " + ", ".join(f"{k} {a} (validated {b})" for k, (a, b) in diff.items()),
            )
        )
    else:
        out.append(("ok", "JAX, NumPy, SciPy, h5py, numba, ExoJAX as in environment.yml"))
    return out
