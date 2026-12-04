#!/bin/bash
# Usage: sbatch ac_day_slurm.sh CAMPAIGN_ROOT RAW_DIR L2_FILE|none
# One-day alternating-code campaign: index, decode, fit (one Slurm task per
# rank, ranks split the time/beam jobs), campaign maps. Submit from the
# workspace directory (the one holding Cargo.toml and m32-reference.bc).
# srun is taken from $SRUN when set (Slurm outside the default PATH).
# Restartable: decoded dwells and finished fits are skipped on resubmission.
#SBATCH --job-name=syisr-ac-day
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=24:00:00
set -euo pipefail
root=${1:?campaign root}
raw=${2:?raw directory}
l2=${3:?L2 file or none}
src=${SLURM_SUBMIT_DIR:?submit from the workspace directory}
export PATH=$HOME/.cargo/bin:$PATH LC_ALL=C LANG=C
export HDF5_DIR=${HDF5_DIR:-${CONDA_ROOT:-/opt/conda}}
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$root/logs" "$root/bin"
cd "$src"
if [ ! -x "$root/bin/syisr_ac" ]; then
  export CARGO_TARGET_DIR=/tmp/syisr-ac-target-$SLURM_JOB_ID
  CARGO_BUILD_JOBS=32 cargo build --release --locked --bin syisr_ac >"$root/logs/build.log" 2>&1
  CARGO_BUILD_JOBS=32 cargo build --release --manifest-path plots/Cargo.toml --bin syisr-progress-plot >>"$root/logs/build.log" 2>&1
  cp "$CARGO_TARGET_DIR/release/syisr_ac" "$CARGO_TARGET_DIR/release/syisr-progress-plot" "$root/bin/"
  rm -rf "$CARGO_TARGET_DIR"
  git rev-parse HEAD >"$root/logs/source-commit.txt"
fi
cp -n m32-reference.bc "$root/" 2>/dev/null || true
if [ ! -f "$root/campaign.h5" ]; then
  "$root/bin/syisr_ac" index "$raw" "$src/m32-reference.bc" "$l2" "$root" >"$root/logs/index.log" 2>&1
fi
if [ ! -f "$root/DECODE_COMPLETE" ]; then
  "${SRUN:-srun}" -n1 -c"$SLURM_NTASKS" --cpu-bind=none "$root/bin/syisr_ac" decode "$root" "$SLURM_NTASKS" >"$root/logs/decode.log" 2>&1
fi
# Ranks from the Slurm task variables, passed explicitly; logged for checking.
"${SRUN:-srun}" bash -c 'echo "task $SLURM_PROCID/$SLURM_NTASKS PMI=${PMI_RANK:-}/${PMI_SIZE:-} OMPI=${OMPI_COMM_WORLD_RANK:-}"' >"$root/logs/ranks.txt" 2>&1
"${SRUN:-srun}" bash -c 'export OMPI_COMM_WORLD_RANK=$SLURM_PROCID OMPI_COMM_WORLD_SIZE=$SLURM_NTASKS; exec "$0" "$@"' \
  "$root/bin/syisr_ac" fit "$root" 48 >"$root/logs/fit.log" 2>&1
"$root/bin/syisr-progress-plot" "$root" "$root/plots" >"$root/logs/plot.log" 2>&1
touch "$root/COMPLETE"
