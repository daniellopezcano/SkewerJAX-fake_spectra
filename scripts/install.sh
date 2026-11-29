#!/usr/bin/env bash
# The installation of SkewerJAX-fake_spectra in one command (README: Installation). From anywhere in a clone:
#
#   bash scripts/install.sh                 # the conda environment sjx-fs and the notebooks' kernel sjx-fs
#   bash scripts/install.sh --env NAME      # another environment (and kernel) name
#   bash scripts/install.sh --no-check      # without tests/check.py at the end
#
# 1. fake_spectra: the git submodule external/fake_spectra at its validated commit, with its own submodule (the CLOUDY
#    tables), fetched when the clone was made without --recurse-submodules;
# 2. SkewerJAX-core: ../SkewerJAX-core, next to this repository (SkewerJAX-stats and SkewerJAX-convergence use the same
#    copy), cloned when missing from the same GitHub account as this clone's origin (or $SKEWERJAX_CORE_URL);
# 3. the conda environment of environment.yml (fake_spectra built from external/, SkewerJAX-core and this repository
#    editable); when it exists already, the three are installed into it again (after a pull, or a new submodule commit);
# 4. the Jupyter kernel of the notebooks;
# 5. tests/check.py: the installation, its versions against those of results/, one TNG50-4 check (skipped without data).
#
# Needs git, conda, and a C++ compiler with OpenMP (fake_spectra builds a single-threaded engine without it).
set -euo pipefail

ENV=sjx-fs
CHECK=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env) ENV="$2"; shift 2 ;;
        --no-check) CHECK=0; shift ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
    echo "$ENV exists: installing fake_spectra, SkewerJAX-core and this repository into it again"
    conda run --no-capture-output -n "$ENV" pip install ./external/fake_spectra -e "$CORE" -e ".[dev,notebooks]"
else
    conda env create -f environment.yml -n "$ENV"
fi

step "the Jupyter kernel $ENV"
conda run --no-capture-output -n "$ENV" python -m ipykernel install --user --name "$ENV" --display-name "$ENV"

if [[ "$CHECK" == 1 ]]; then
    step "tests/check.py"
    conda run --no-capture-output -n "$ENV" python tests/check.py
fi

printf '\nDone: conda activate %s\n' "$ENV"
