#!/usr/bin/env bash
# Usage: sbatch noise_raw.slurm OUT_DIR TAG TAIL_SAMPLES RAW_FILE...
# Per-minute far-range noise power of a narrowband raw recording.
#SBATCH --job-name=noise-raw
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=4:00:00
set -euo pipefail
out=${1:?output directory}
tag=${2:?tag}
tail=${3:?tail samples}
shift 3
export PATH=$HOME/.cargo/bin:$PATH
export LC_ALL=C LANG=C RAYON_NUM_THREADS=16
export HDF5_DIR=${CONDA_ROOT:-/opt/conda}
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
src=${SLURM_SUBMIT_DIR:?submit from the crate directory}
mkdir -p "$out/logs" "$out/bin"
cd "$src"
export CARGO_TARGET_DIR=/tmp/ionline-noise-target-$SLURM_JOB_ID
CARGO_BUILD_JOBS=16 cargo build --release --locked --bin ionline_noise >"$out/logs/build-$tag.log" 2>&1
cp "$CARGO_TARGET_DIR/release/ionline_noise" "$out/bin/ionline_noise"
git rev-parse HEAD >"$out/logs/source-commit-$tag.txt"
"$out/bin/ionline_noise" raw "$out/noise_power_$tag.h5" "$tail" "$@" >"$out/logs/raw-$tag.log" 2>&1
rm -rf "$CARGO_TARGET_DIR"
