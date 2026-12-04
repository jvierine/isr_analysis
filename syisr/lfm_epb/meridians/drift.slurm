#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=epb-alt-drift
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?code}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np "$SLURM_NTASKS" ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python syisr/lfm_epb/meridians/drift.py "${2:?root}"
