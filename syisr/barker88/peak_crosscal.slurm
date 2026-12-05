#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=bk88-peakcal
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 8 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/peak_crosscal.py "${2:-${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313_snr1}"
