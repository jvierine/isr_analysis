#!/bin/bash
# Usage: sbatch ac_joint_slurm.sh INPUT_ROOT OUT_ROOT BOOTSTRAPS [JOB_FILTER]
# JOB_FILTER: "all" (default) or a substring of job ids, e.g. el16384 (vertical).
# Joint full-profile inversion (syisr_joint) of every job in INPUT_ROOT, which
# must hold campaign.h5, decoded/, gated fits/ and m32-reference.bc. Ranks are
# Slurm tasks, with one Rayon thread per allocated CPU; completed fits are skipped.
# srun is taken from $SRUN when set. Submit from the workspace directory.
#SBATCH --job-name=syisr-joint
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --time=72:00:00
set -euo pipefail
input=${1:?input root}
out=${2:?output root}
boot=${3:?bootstrap draws (0 or >= 32)}
job=${4:-all}
src=${SLURM_SUBMIT_DIR:?submit from the workspace directory}
export PATH=$HOME/.cargo/bin:$PATH LC_ALL=C LANG=C
export HDF5_DIR=${HDF5_DIR:-${CONDA_ROOT:-/opt/conda}}
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SYISR_JOINT_PROGRESS=1
mkdir -p "$out/logs" "$out/bin" "$out/joint-fits" "$out/joint-failures"
cd "$src"
if [ ! -x "$out/bin/syisr_joint" ]; then
  export CARGO_TARGET_DIR=/tmp/syisr-joint-target-$SLURM_JOB_ID
  CARGO_BUILD_JOBS=32 cargo build --release --locked --bin syisr_joint --bin syisr_ac >"$out/logs/build.log" 2>&1
  cp "$CARGO_TARGET_DIR/release/syisr_joint" "$CARGO_TARGET_DIR/release/syisr_ac" "$out/bin/"
  rm -rf "$CARGO_TARGET_DIR"
  git rev-parse HEAD >"$out/logs/source-commit.txt"
fi
ln -sfn "$input/campaign.h5" "$out/campaign.h5"
ln -sfn joint-fits "$out/fits"
"${SRUN:-srun}" bash -c 'export OMPI_COMM_WORLD_RANK=$SLURM_PROCID OMPI_COMM_WORLD_SIZE=$SLURM_NTASKS; exec "$0" "$@"' \
  "$out/bin/syisr_joint" "$input" "$job" "$boot" "$out" >"$out/logs/joint.log" 2>&1
if [ "$job" = all ]; then touch "$out/COMPLETE"; fi
