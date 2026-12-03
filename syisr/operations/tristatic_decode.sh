#!/bin/bash
# Usage: tristatic_decode.sh STATION DAY RAW_ROOT OUT_ROOT REFERENCE_CODE SYISR_AC_BIN
# Index and decode one remote-station day (e.g. DZ or WC) of alternating-code
# data into native 20 us lag products, with no receiver-delay correction:
# half-path labels are c*(t - gate front)/2, and the remote delay is applied
# in the tri-static fit (memo 93: equal to Sanya's). RAW_ROOT/STATION/DAY
# holds the raw recordings; output goes to OUT_ROOT/STATION-DAY.
set -euo pipefail
st=${1:?station}; day=${2:?YYYYMMDD}; raw=${3:?raw root}; root=${4:?output root}
ref=${5:?m32-reference.bc}; ac=${6:?syisr_ac binary}
out=$root/$st-$day
mkdir -p "$out"
cp -n "$ref" "$out/m32-reference.bc"
export SYISR_NATIVE_GATES=1 SYISR_RANGE_DELAY_US=0 SYISR_MAX_ALTITUDE_KM=1500
[ -f "$out/campaign.h5" ] || "$ac" index "$raw/$st/$day" "$out/m32-reference.bc" none "$out"
"$ac" decode "$out" "${SLURM_CPUS_PER_TASK:-32}"
touch "$out/DECODE_COMPLETE"
