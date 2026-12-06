#!/bin/bash
# Usage: sbatch ac_shared_slurm.sh INPUT_ROOT OUT_ROOT MAX_ITER [PREVIOUS_SWEEP]
# Shared-composition inversion (syisr_shared): one 30 min window per rank,
# all beams of the window share the H+ (and He+) transition. INPUT_ROOT holds
# campaign.h5, decoded/, gated fits/, references/ and m32-reference.bc.
# Warm starts from SYISR_JOINT_SEED_ROOT when set. Ranks are Slurm tasks;
# finished windows are skipped. srun is taken from $SRUN when set. Submit from
# the workspace directory.
#SBATCH --job-name=syisr-shared
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=72:00:00
set -euo pipefail
input=${1:?input root}
out=${2:?output root}
maxiter=${3:?maximum iterations}
# A complete earlier sweep adds the temporal H+ prior and seeds from it.
previous=${4:-none}
src=${SLURM_SUBMIT_DIR:?submit from the workspace directory}
export PATH=$HOME/.cargo/bin:$PATH LC_ALL=C LANG=C
export HDF5_DIR=${HDF5_DIR:-${CONDA_ROOT:-/opt/conda}}
export RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,$HDF5_DIR/lib"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$out/logs" "$out/bin" "$out/shared-windows" "$out/joint-fits" "$out/failures"
cd "$src"
if [ ! -x "$out/bin/syisr_shared" ]; then
  export CARGO_TARGET_DIR=/tmp/syisr-shared-target-$SLURM_JOB_ID
  CARGO_BUILD_JOBS=32 cargo build --release --locked --bin syisr_shared >"$out/logs/build.log" 2>&1
  cp "$CARGO_TARGET_DIR/release/syisr_shared" "$out/bin/"
  rm -rf "$CARGO_TARGET_DIR"
  git rev-parse HEAD >"$out/logs/source-commit.txt"
fi
ln -sfn "$input/campaign.h5" "$out/campaign.h5"
"${SRUN:-srun}" bash -c 'export OMPI_COMM_WORLD_RANK=$SLURM_PROCID OMPI_COMM_WORLD_SIZE=$SLURM_NTASKS; exec "$0" "$@"' \
  "$out/bin/syisr_shared" "$input" all "$out" "$previous" "$maxiter" >"$out/logs/shared.log" 2>&1
touch "$out/COMPLETE"
