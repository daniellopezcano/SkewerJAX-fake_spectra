#!/usr/bin/env bash
# Build fake_spectra at each of the commits this repository compares (skewerjax_fs/versions.py, FS_VERSIONS), side by
# side, so that both stay runnable from the same environment (README: Installation, fake_spectra versions):
#
#   bash scripts/build_fake_spectra.sh                  # every version of FS_VERSIONS that is not built yet
#   bash scripts/build_fake_spectra.sh bee01c8          # one version (its short commit)
#   bash scripts/build_fake_spectra.sh --force ff5844d  # build it again
#
# Run it with the environment's Python on PATH (scripts/install.sh calls it through `conda run`). Each version goes to
# external/builds/fs_<commit>/ (git-ignored): the sources of that commit (git archive of the submodule
# external/fake_spectra, the commit fetched from GitHub when the clone does not have it, e.g. a pull request's head),
# its CLOUDY tables from the submodule's own submodule, compiled with OpenMP by `pip install --target`, and BUILD.json
# (the commit, the date, the compiler, whether the C engine is linked to OpenMP). skewerjax_fs.versions.use_fake_spectra
# puts the build of FS_VERSION first on sys.path.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO/external/fake_spectra"
BUILDS="$REPO/external/builds"
FORCE=0
WANT=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) WANT+=("$1"); shift ;;
    esac
done
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v python >/dev/null || die "no python on PATH: run inside the environment (conda run -n sjx-fs bash $0)"
[[ -e "$SRC/.git" ]] || die "$SRC is not a checkout: git submodule update --init --recursive"
# short commit -> full commit and the ref to fetch it from, as skewerjax_fs/versions.py lists them
mapfile -t TABLE < <(cd "$REPO" && python -c "
from skewerjax_fs.versions import FS_VERSIONS
for k, v in FS_VERSIONS.items():
    print(k, v['commit'], v.get('fetch', ''))
")
[[ ${#WANT[@]} -gt 0 ]] || WANT=($(printf '%s\n' "${TABLE[@]}" | awk '{print $1}'))

for short in "${WANT[@]}"; do
    line="$(printf '%s\n' "${TABLE[@]}" | awk -v k="$short" '$1 == k')"
    [[ -n "$line" ]] || die "$short is not a version of skewerjax_fs/versions.py FS_VERSIONS"
    read -r _ full fetch <<<"$line"
    dest="$BUILDS/fs_$short"
    if [[ -f "$dest/BUILD.json" && "$FORCE" == 0 ]]; then
        echo "fake_spectra $short: built already ($dest; --force to build again)"
        continue
    fi
    printf '\n==> fake_spectra %s (%s)\n' "$short" "$full"
    if ! git -C "$SRC" cat-file -e "$full^{commit}" 2>/dev/null; then
        echo "fetching $full from origin${fetch:+ ($fetch)}"
        git -C "$SRC" fetch origin ${fetch:+"$fetch"} "$full" || die "cannot fetch $full"
    fi
    tables="$(git -C "$SRC" ls-tree "$full" fake_spectra/cloudy_tables | awk '{print $3}')"
    have="$(git -C "$SRC/fake_spectra/cloudy_tables" rev-parse HEAD 2>/dev/null || true)"
    [[ -n "$tables" && "$tables" == "$have" ]] || die "the CLOUDY tables of $short ($tables) are not those checked out in the submodule ($have)"
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    git -C "$SRC" archive "$full" | tar -x -C "$work"
    cp -a "$SRC/fake_spectra/cloudy_tables/." "$work/fake_spectra/cloudy_tables/"
    rm -rf "$dest"
    mkdir -p "$dest"
    # the environment's numpy and setuptools (no isolated build): the extension is built against the numpy it runs with
    python -m pip install --no-deps --no-build-isolation --no-compile --target "$dest" "$work" >"$dest/build.log" 2>&1 \
        || { tail -30 "$dest/build.log"; die "the build of $short failed ($dest/build.log)"; }
    so="$(ls "$dest"/fake_spectra/_spectra_priv*.so | head -1)"
    omp=false
    ldd "$so" | grep -qE 'libgomp|libomp|libiomp' && omp=true
    python - "$dest" "$short" "$full" "$omp" <<'EOF'
import json, subprocess, sys, sysconfig, time
dest, short, full, omp = sys.argv[1:]
cc = sysconfig.get_config_var("CC").split()[0]
ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
json.dump(dict(version=short, commit=full, built=time.strftime("%Y-%m-%d %H:%M"), compiler=ver, openmp=omp == "true",
               python=sys.version.split()[0]), open(f"{dest}/BUILD.json", "w"), indent=1)
EOF
    rm -rf "$work"
    trap - EXIT
    [[ "$omp" == true ]] || echo "WARNING: fake_spectra $short is not linked to OpenMP: single-threaded" >&2
    echo "fake_spectra $short built in $dest (OpenMP: $omp)"
done
