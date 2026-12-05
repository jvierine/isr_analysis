#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=bk88-clutter
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
ROOT=${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 16 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/clutter_reduce.py "$ROOT"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/prepare_qa.py "$ROOT" zenith_clutter_rti.h5 qa_clutter.h5
