#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=bk88-zenith
set -euo pipefail
export PATH=$HOME/.cargo/bin:${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
cd "${1:?source checkout}"
cargo test --release -j16 --manifest-path barker88/Cargo.toml
cargo build --release -j16 --manifest-path barker88/Cargo.toml
ROOT=${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/${2:-20230312}
barker88/target/release/barker88 validate "$ROOT/inverse_filter_validation.h5"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 16 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/zenith.py "$PWD/barker88/target/release/barker88" "$ROOT"
