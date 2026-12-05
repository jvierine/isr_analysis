#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=bk88-low250
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 5 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/low_altitude.py "${2:?root}"
