#!/usr/bin/env bash
# Run from the Avaruus BELLA experiment directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=$(pwd)
out=${1:-run-live-$(date -u +%Y%m%dT%H%M%SZ)}
export EISCAT_IRI_DRIVER=${EISCAT_IRI_DRIVER:-"$data/iri_driver"}
export EISCAT_IRI_DATA=${EISCAT_IRI_DATA:-"$HOME/src/guisdap26/legacy/guisdap-current/share/iri"}
export EISCAT_EQUAL_TEMPERATURE_BELOW_KM=${EISCAT_EQUAL_TEMPERATURE_BELOW_KM:-120}
export EISCAT_MSIS_DRIVERS=${EISCAT_MSIS_DRIVERS:-"108.4 126.6 13"}
export EISCAT_BELLA_DECODED_ZERO_LAG=${EISCAT_BELLA_DECODED_ZERO_LAG:-1}
export EISCAT_LAUNCH_EPOCH=$(date +%s.%N)
exec mpirun --stdin none -np 128 --map-by core --bind-to core \
  "$data/mpi-venv/bin/python" "$here/run_bella_mpi.py" --live \
  "$here/target/release/eiscat-analysis" "$data/layout.h5" "$data/raw" "$out"
