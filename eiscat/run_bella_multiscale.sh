#!/usr/bin/env bash
# Run on one shared-memory node. The input directory must contain one UTC day.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 LAYOUT RECORD_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$3"
out=$(cd "$3" && pwd)
export EISCAT_JOBS=${EISCAT_JOBS:-128}
export RAYON_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cargo build --release --manifest-path "$here/Cargo.toml"
now() { perl -MTime::HiRes=time -e 'printf "%.6f\n", time'; }
now >"$out/start_epoch"
previous=
unset EISCAT_INITIAL_PROFILE_DIR EISCAT_INITIAL_WINDOW_SECONDS
for cadence in 1800 540 60; do
    if [[ -n $previous ]]; then
        export EISCAT_INITIAL_PROFILE_DIR="$out/$previous"
        export EISCAT_INITIAL_WINDOW_SECONDS="$previous"
    fi
    now >"$out/start_$cadence"
    EISCAT_WINDOW_SECONDS="$cadence" bash "$here/run_windows.sh" "$1" "$2" "$out/$cadence" 0
    compgen -G "$out/$cadence/*.h5" >/dev/null || { echo "No usable fits at cadence $cadence" >&2; exit 1; }
    now >"$out/finish_$cadence"
    previous=$cadence
done
cp "$out/finish_60" "$out/finish_epoch"
