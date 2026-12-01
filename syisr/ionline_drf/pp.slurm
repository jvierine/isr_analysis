#!/usr/bin/env bash
# Gated AC plasma-parameter fits from the 200 kHz ion-line Digital RF channel.
# Usage (from syisr/): sbatch ionline_drf/pp.slurm DRF_ROOT START_UNIX END_UNIX OUT_ROOT [WINDOW_S] [NBOOT] [PHASE_TABLE]
# PHASE_TABLE: m32-reference.bc (64-code strong cycle, default) or m32-rows00-31.bc
# (2026-11-21: first 32 codes only, a weak code; half-baud lags are not formed).
#SBATCH --job-name=ionline-pp
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
#SBATCH --time=48:00:00
set -euo pipefail
drf=${1:?drf root}; t0=${2:?start}; t1=${3:?end}; out=${4:?output root}
window=${5:-300}; nboot=${6:-32}; table=${7:-m32-reference.bc}
export PATH=$SLURM_BIN:$HOME/.cargo/bin:$PATH
export LC_ALL=C LANG=C RAYON_NUM_THREADS=1 HDF5_DIR=$CONDA_ROOT
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
export CARGO_TARGET_DIR=/tmp/syisr-ac-pp-$SLURM_JOB_ID
src=${SLURM_SUBMIT_DIR:?submit from syisr/}
mkdir -p "$out/logs" "$out/bin"
cd "$src"
cargo build --release --locked -j 32 --bin syisr_ac >"$out/logs/build.log" 2>&1
cp "$CARGO_TARGET_DIR/release/syisr_ac" "$out/bin/"
cp "$table" "$out/"
tab="$out/$(basename "$table")"
git rev-parse HEAD >"$out/source-commit.txt"
srun --mpi=none --ntasks=128 --cpu-bind=cores "$out/bin/syisr_ac" decode-drf-campaign \
  "$drf" "$t0" "$t1" "$out" "$window" "$tab" >"$out/logs/decode.log" 2>&1
"$out/bin/syisr_ac" assemble-drf "$out" "$drf" "$tab" >"$out/logs/assemble.log" 2>&1
srun --mpi=none --ntasks=128 --cpu-bind=cores "$out/bin/syisr_ac" fit "$out" "$nboot" \
  >"$out/logs/fit.log" 2>&1
date -u >"$out/COMPLETE"
