#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=7
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --job-name=epb-mean-power
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
code=${1:?code};out=${2:?out};mpi=${CONDA_ROOT:-/opt/conda}/envs/py311
"$mpi/bin/mpirun" -np "$SLURM_NTASKS" "$mpi/bin/python" "$code/syisr/lfm_epb/coherent_evidence/mean_power.py" ${OUTPUT_ROOT:?set OUTPUT_ROOT}/lfm_epb/20260301/multibeam/parts "$out/mean_power"
