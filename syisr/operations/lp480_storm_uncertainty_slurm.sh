#!/usr/bin/env bash
# Add provisional parameter errors to immutable Sanya storm fits.
set -euo pipefail
export LC_ALL=C LANG=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export LD_LIBRARY_PATH=${CONDA_ROOT:-/opt/conda}/lib:${LD_LIBRARY_PATH:-}
export SYISR_LP480_TOP_KM=1800 SYISR_FIX_HELIUM_ZERO=1
base=${OUTPUT_ROOT:?set OUTPUT_ROOT}
root=$base/sanya-may2024-uncertainty
original=$base/syisr-month-lp480-covariance-202405-128-20261123/days
calibrated=$base/syisr-lp480-topside-calibrated-2024/202405/snapshot
binary=$root/source/syisr/target/release/syisr_lp480
export root original calibrated binary
fit_window() {
    local time=$1
    local day
    day=$(date -u -d "@$time" +%Y%m%d)
    local dayroot=$original/$day
    local nominal=$dayroot/final/$time.h5
    local normal=$root/normal/$time.h5
    local output=$root/h5/$time.h5
    [[ -s "$output" ]] && return 0
    "$binary" uncertainty-normal "$dayroot/input" "$nominal" "$normal" &&
    ${CONDA_ROOT:-/opt/conda}/bin/python "$root/lp480_export_uncertainty.py" "$normal" "$calibrated/$time.h5" "$output"
}
export -f fit_window
mkdir -p "$root"/{normal,h5,logs}
if [[ ${1:-} == pilot ]]; then
    fit_window 1715392800
else
    id=$(printf '202405%02d' "${SLURM_ARRAY_TASK_ID:?}")
    find -L "$original/$id/final" -maxdepth 1 -type f -name '[0-9]*.h5' -printf '%f\n' |
        sed -n 's/^\([0-9]\{10\}\)\.h5$/\1/p' |
        xargs -r -P "${SLURM_CPUS_PER_TASK:-1}" -I '{}' bash -c 'fit_window "$1" >"$root/logs/$1.log" 2>&1' _ '{}'
fi
