#!/usr/bin/env bash
# Run from the Avaruus BELLA experiment directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=$(pwd)
out=$(mkdir -p "${1:-production-covariance}" && cd "${1:-production-covariance}" && pwd)
export EISCAT_IRI_DRIVER=${EISCAT_IRI_DRIVER:-"$data/iri_driver"}
export EISCAT_IRI_DATA=${EISCAT_IRI_DATA:-"$HOME/src/guisdap26/legacy/guisdap-current/share/iri"}
export EISCAT_EQUAL_TEMPERATURE_BELOW_KM=120
export EISCAT_MSIS_DRIVERS="108.4 126.6 13"
export EISCAT_BELLA_DECODED_ZERO_LAG=1
export EISCAT_JOBS=${EISCAT_JOBS:-64} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
export EISCAT_TOPSIDE_GATE_WIDTH_KM=25
unset EISCAT_ADAPTIVE_TOPSIDE EISCAT_VALIDATE_HOLDOUT EISCAT_LAG_COVARIANCE EISCAT_INITIAL_PROFILE_DIR
runner=$here/run_windows.sh
EISCAT_WINDOW_SECONDS=1800 bash "$runner" "$data/layout.h5" "$data/raw" "$out/30min" 0
EISCAT_LAG_COVARIANCE=estimate EISCAT_WINDOW_SECONDS=540 \
    EISCAT_INITIAL_WINDOW_SECONDS=1800 EISCAT_INITIAL_PROFILE_DIR="$out/30min" \
    bash "$runner" "$data/layout.h5" "$data/raw" "$out/9min" 0
EISCAT_ADAPTIVE_TOPSIDE=1 EISCAT_LAG_COVARIANCE=fit EISCAT_WINDOW_SECONDS=60 \
    EISCAT_INITIAL_WINDOW_SECONDS=540 EISCAT_INITIAL_PROFILE_DIR="$out/9min" \
    bash "$runner" "$data/layout.h5" "$data/raw" "$out/1min" 0
