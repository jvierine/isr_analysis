#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --job-name=bk88-template
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
ROOT=${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313
cp ${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230312/inverse_filter_validation.h5 "$ROOT/"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/lowrange_audit.py "$ROOT"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/boundary_model.py "$ROOT" ${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230312/qa.h5
