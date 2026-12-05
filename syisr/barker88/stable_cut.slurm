#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=bk88-stablecut
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source}"
ROOT="${2:?root}"
export PYTHONPATH="$PWD/.runtime/movie${PYTHONPATH:+:$PYTHONPATH}"
if [ "${3:-pilot}" = pilot ] && [ ! -f "$ROOT/flux_operator.npz" ]; then
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/flux_invert.py "$ROOT" export_operator
fi
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/stable_cut_movie.py "$ROOT" "${3:-pilot}"
