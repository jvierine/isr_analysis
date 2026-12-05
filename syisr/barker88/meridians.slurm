#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=bk88-meridian
set -euo pipefail
export PATH=$HOME/.cargo/bin:${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source}"
ROOT="${2:?data root}"
export HDF5_DIR=${CONDA_ROOT:-/opt/conda}
export RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
cargo build --release -j5 --manifest-path barker88/Cargo.toml --bin meridian_geometry
mkdir -p "$ROOT/meridians"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 5 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python -c 'from mpi4py import MPI;import subprocess,sys;subprocess.run(["barker88/target/release/meridian_geometry",sys.argv[1],str(MPI.COMM_WORLD.rank)],check=True)' "$ROOT/meridians"
if [ ! -f "$ROOT/low_altitude/beam_drift_only.h5" ]; then
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 5 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/low_altitude.py "$ROOT"
fi
export PYTHONPATH="$PWD/.runtime/movie${PYTHONPATH:+:$PYTHONPATH}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/meridians.py "$ROOT"
