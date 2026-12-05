#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=bk88-fixed-beams
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 8 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/flux_invert.py "${2:?data root}" radar_support
