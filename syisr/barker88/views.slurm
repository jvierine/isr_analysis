#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=bk88-views
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
ROOT=${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/prepare_views.py "$ROOT"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/drift.py "$ROOT"
