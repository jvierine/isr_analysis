#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=bk88-flux
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
ROOT="${3:-${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 16 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/flux_invert.py "$ROOT" "${2:-pilot}"

if [ "${2:-pilot}" = full ]; then
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/combine_flux.py "$ROOT"
fi
if [ "${2:-pilot}" = full ]; then
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/prepare_ambiguity.py "$ROOT"
fi
