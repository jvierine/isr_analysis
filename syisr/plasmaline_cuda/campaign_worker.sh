#!/usr/bin/env bash
set -euo pipefail
device="$1"
cd ${ISR_ANALYSIS_ROOT:-$HOME/src/isr_analysis}/syisr/plasmaline_cuda
args=(campaign.py ${DATA_ROOT:?set DATA_ROOT}/L0/2026/plasmaline/20261125 ${OUTPUT_ROOT:?set OUTPUT_ROOT}/plasmaline-20261125 --device "$device" --shard "$device" --shards 3 --range-step-us 2)
${CONDA_ROOT:-/opt/conda}/bin/conda run --no-capture-output -n base python -u "${args[@]}" --stop-utc 1795568460
exec ${CONDA_ROOT:-/opt/conda}/bin/conda run --no-capture-output -n base python -u "${args[@]}"
