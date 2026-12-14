#!/usr/bin/env bash
# The installation of SkewerJAX-fake_spectra in one command (README: Installation). From anywhere in a clone:
#
#   bash scripts/install.sh                 # the conda environment sjx-fs and the notebooks' kernel sjx-fs
#   bash scripts/install.sh --env NAME      # another environment (and kernel) name
#   bash scripts/install.sh --no-check      # without tests/check.py at the end
#
# 1. fake_spectra: the git submodule external/fake_spectra (upstream at bee01c8, the head of pull request #77), with its
#    own submodule (the CLOUDY tables), fetched when the clone was made without --recurse-submodules;
# 2. SkewerJAX-core: ../SkewerJAX-core, next to this repository (SkewerJAX-stats and SkewerJAX-convergence use the same
#    copy), cloned when missing from the same GitHub account as this clone's origin (or $SKEWERJAX_CORE_URL);
# 3. the conda environment of environment.yml (SkewerJAX-core and this repository editable); when it exists already,
#    both are installed into it again (after a pull);
# 4. fake_spectra, built once per version this repository compares (skewerjax_fs/versions.py FS_VERSIONS: ff5844d and
#    bee01c8) into external/builds/fs_<commit>/ (scripts/build_fake_spectra.sh); $SKEWERJAX_FS_VERSION picks one, default
#    bee01c8. A copy installed into the environment itself (by an earlier install.sh) is removed: fake_spectra is always
#    one of the builds;
# 5. the Jupyter kernel of the notebooks;
# 6. tests/check.py: the installation, its versions against those of results/, the TNG50-4 check (skipped without data).
#
# Needs git, conda, and a C++ compiler with OpenMP (fake_spectra builds a single-threaded engine without it).
set -euo pipefail

ENV=sjx-fs
CHECK=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env) ENV="$2"; shift 2 ;;
        --no-check) CHECK=0; shift ;;
        -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (--help)" >&2; exit 2 ;;
    esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE="$(dirname "$REPO")/SkewerJAX-core"
step() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v git >/dev/null || die "git is not installed"
command -v conda >/dev/null || die "conda is not on PATH (README: Installation, without conda)"
command -v c++ >/dev/null || command -v g++ >/dev/null || die "no C++ compiler (c++ or g++): fake_spectra is built from source"

step "fake_spectra: the submodule external/fake_spectra"
git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 || die "$REPO is not a git clone: git clone --recurse-submodules <url>"
git -C "$REPO" submodule update --init --recursive
git -C "$REPO" submodule status --recursive

step "SkewerJAX-core: $CORE"
if [[ -d "$CORE/.git" ]]; then
    echo "found, at $(git -C "$CORE" log -1 --format='%h %s')"
else
    [[ -e "$CORE" ]] && die "$CORE exists but is not a git clone"
    url="${SKEWERJAX_CORE_URL:-}"
    if [[ -z "$url" ]]; then
        origin="$(git -C "$REPO" remote get-url origin 2>/dev/null || true)"
        if [[ "$origin" == *SkewerJAX-fake_spectra* ]]; then
            url="${origin/SkewerJAX-fake_spectra/SkewerJAX-core}"
        else
            url="https://github.com/daniellopezcano/SkewerJAX-core.git"
        fi
    fi
    echo "cloning $url"
    git clone "$url" "$CORE"
fi

step "the conda environment $ENV"
cd "$REPO"
if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
    echo "$ENV exists: installing SkewerJAX-core and this repository into it again"
    conda run --no-capture-output -n "$ENV" pip install -e "$CORE" -e ".[dev,notebooks]"
else
    conda env create -f environment.yml -n "$ENV"
fi

step "fake_spectra: one build per version (external/builds/)"
if conda run -n "$ENV" pip show fake_spectra >/dev/null 2>&1; then
    echo "removing the fake_spectra installed into $ENV itself: the builds of external/builds/ replace it"
    conda run --no-capture-output -n "$ENV" pip uninstall -y fake_spectra
fi
conda run --no-capture-output -n "$ENV" bash scripts/build_fake_spectra.sh

step "the Jupyter kernel $ENV"
conda run --no-capture-output -n "$ENV" python -m ipykernel install --user --name "$ENV" --display-name "$ENV"

if [[ "$CHECK" == 1 ]]; then
    step "tests/check.py"
    conda run --no-capture-output -n "$ENV" python tests/check.py
fi

printf '\nDone: conda activate %s\n' "$ENV"
