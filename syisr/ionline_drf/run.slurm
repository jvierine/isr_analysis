#!/usr/bin/env bash
# Usage: sbatch run.slurm RAW_DIR OUT_ROOT RX_CENTER_HZ PREFIX...
#SBATCH --job-name=ionline-drf
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=24:00:00
set -euo pipefail
raw=${1:?raw directory}
out=${2:?output root}
rx=${3:?receiver centre frequency in Hz}
shift 3
export PATH=${SLURM_BIN:-/usr/bin}:$HOME/.cargo/bin:$PATH
export LC_ALL=C LANG=C RAYON_NUM_THREADS=16
export HDF5_DIR=${CONDA_ROOT:-/opt/conda}
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
src=${SLURM_SUBMIT_DIR:?submit from the crate directory}
mkdir -p "$out/logs" "$out/bin"
rm -f "$out/FAILED"
trap 'date -u >"$out/FAILED"' ERR
cd "$src"
# Node-local target directory: concurrent jobs must not share build products.
export CARGO_TARGET_DIR=/tmp/ionline-drf-target-$SLURM_JOB_ID
CARGO_BUILD_JOBS=16 cargo build --release --locked --bin ionline_drf >"$out/logs/build.log" 2>&1
CARGO_BUILD_JOBS=16 cargo test --release --locked --lib >"$out/logs/tests.log" 2>&1
cp "$CARGO_TARGET_DIR/release/ionline_drf" "$out/bin/ionline_drf"
sha256sum "$out/bin/ionline_drf" >"$out/binary-sha256.txt"
export SOURCE_GIT_COMMIT=$(git rev-parse HEAD)
if [ ! -f "$out/processing.h5" ]; then
  "$out/bin/ionline_drf" catalogue "$raw" "$out" "$rx" "$@" >"$out/logs/catalogue.log" 2>&1
fi
srun --mpi=none --ntasks=128 --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1 \
  "$out/bin/ionline_drf" worker "$raw" "$out" >"$out/logs/worker.log" 2>"$out/logs/worker.err"
"$out/bin/ionline_drf" status "$out" >"$out/logs/status.log"
date -u >"$out/COMPLETE"
