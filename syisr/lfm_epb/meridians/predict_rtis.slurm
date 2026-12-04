#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=epb-prediction
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$HOME/.cargo/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?code}"
export HDF5_DIR=${CONDA_ROOT:-/opt/conda}
export RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
export CARGO_TARGET_DIR=${ISR_ANALYSIS_ROOT:-$HOME/src/isr_analysis}/syisr/target
cargo build -j 8 --release --manifest-path syisr/Cargo.toml --bin lfm_epb_cavity
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np "$SLURM_NTASKS" ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python syisr/lfm_epb/meridians/predict_rtis.py "${2:?root}" "$CARGO_TARGET_DIR/release/lfm_epb_cavity"
