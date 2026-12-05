#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=bk88-expanded-view
set -euo pipefail
export PATH=$HOME/.cargo/bin:${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SYISR_BEAM_MODE=wide2
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
cd "${1:?source checkout}"
ROOT=${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313
cargo build --release -j16 --manifest-path barker88/Cargo.toml --bin flux_geometry
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 16 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/geometry_mpi.py "$ROOT" "$PWD/barker88/target/release/flux_geometry"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 16 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/flux_invert.py "$ROOT" coverage
