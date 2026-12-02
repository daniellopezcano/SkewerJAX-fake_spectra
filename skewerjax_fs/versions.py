"""The versions of the two codes and of their dependencies that the stored results were measured with (``VALIDATED``),
and how the installed ones compare (``compare``: ``tests/check.py`` reports it, ``scripts/run_scaling.py`` warns before
it measures).

Every record holds the versions of its own run (``code_versions``: fake_spectra's version and the commit of the
submodule ``external/fake_spectra``, SkewerJAX-core's version and commit; ``measure.machine_metadata``: the other
packages). ``VALIDATED`` is the installation of the second campaign (``results/scaling_v2/``, notebooks 3 and 4):
SkewerJAX-core ``94c7c46`` (2026-11-29). The first campaign (``results/scaling/`` until 2026-12-01, now in git history at ``a2fd60c``; 2026-11-28/29) ran SkewerJAX-core
``e259fc9`` with uncommitted changes, which are commit ``89e8624``; ``94c7c46`` differs from it in one figure function
only (``skewerjax.utils.plotting``, a Matplotlib 3.11 fix), not in anything a run computes. A different installation
still runs, but its times, memory and spectra need not be those of the notebooks: ``compare`` says what differs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAKE_SPECTRA_CLONE = REPO / "external" / "fake_spectra"
VALIDATED = dict(
    fake_spectra=dict(version="2.3.0", commit="ff5844d6fabcbae1b53550428075343ce3c78d04"),  # 2026-09-17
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
"""The versions of the second campaign (``results/scaling_v2/``, 2026-12); the first (``results/scaling/``) ran
SkewerJAX-core ``89e8624`` (the same computation)."""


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
    """The versions of both codes, as each record stores them: fake_spectra (installed version, its folder, and the commit
    of this repository's submodule, ``external/fake_spectra``, which the installed one is built from) and SkewerJAX-core
    (version, folder and commit)."""
    import fake_spectra
    import skewerjax

    core = Path(skewerjax.__file__).resolve().parents[1]
    return dict(
        fake_spectra=dict(
            version=_version("fake_spectra"),
            file=str(Path(fake_spectra.__file__).parent),
            repository_copy=str(FAKE_SPECTRA_CLONE),
            **_git(FAKE_SPECTRA_CLONE),
        ),
        skewerjax=dict(version=_version("skewerjax"), path=str(core), **_git(core)),
        skewerjax_fs=dict(version=_version("skewerjax_fs"), path=str(REPO)),
    )


def fake_spectra_openmp() -> bool | None:
    """Whether the installed fake_spectra's C engine is linked to an OpenMP runtime (``ldd``; None when it cannot be
    told). Without OpenMP its ``setup.py`` builds a single-threaded engine, whose times are not those of the records."""
    import importlib.util

    spec = importlib.util.find_spec("fake_spectra")
    if spec is None or not spec.submodule_search_locations:
        return None
    libs = sorted(Path(next(iter(spec.submodule_search_locations))).glob("_spectra_priv*.so"))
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
    fs = _version("fake_spectra")
    if fs is None:
        out.append(("missing", "fake_spectra is not installed (README: Installation)"))
    else:
        out.append(
            (
                "ok" if fs == v["fake_spectra"]["version"] else "warn",
                f"fake_spectra {fs} installed (validated: {v['fake_spectra']['version']})",
            )
        )
        g = _git(FAKE_SPECTRA_CLONE)
        want = v["fake_spectra"]["commit"]
        if g["commit"] is None:
            out.append(
                (
                    "warn",
                    f"no git checkout at {FAKE_SPECTRA_CLONE} (git submodule update --init --recursive): "
                    f"the commit fake_spectra was built from cannot be checked",
                )
            )
        elif g["commit"] != want or g["dirty"]:
            out.append(
                (
                    "warn",
                    f"external/fake_spectra at {g['commit'][:7]}{' with uncommitted changes' if g['dirty'] else ''}, "
                    f"validated {want[:7]} (git submodule update --init --recursive, then bash scripts/install.sh)",
                )
            )
        else:
            out.append(("ok", f"external/fake_spectra at {want[:7]}"))
        omp = fake_spectra_openmp()
        if omp is False:
            out.append(
                ("warn", "fake_spectra's C engine is not linked to OpenMP: single-threaded, its times are not the records'")
            )
        elif omp:
            out.append(("ok", "fake_spectra's C engine is built with OpenMP"))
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


def recorded_versions(folder=REPO / "results" / "scaling_v2") -> dict:
    """{(fake_spectra commit, SkewerJAX-core commit, uncommitted changes): number of records} of the runs in ``folder``
    (status "ok"; default the second campaign's): the versions the stored results come from."""
    import json
    from collections import Counter

    c = Counter()
    for p in sorted(Path(folder).glob("*.json")):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("status") == "ok" and "versions" in r:
            fs, sj = r["versions"]["fake_spectra"], r["versions"]["skewerjax"]
            c[(fs.get("commit"), sj.get("commit"), bool(sj.get("dirty")))] += 1
    return dict(c)
