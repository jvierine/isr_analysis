#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=bk88-mp4
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${1:?source checkout}"
ROOT="${2:-${OUTPUT_ROOT:?set OUTPUT_ROOT}/barker88/20230313}"
if [ ! -f "$ROOT/radar_support_mask.h5" ]; then
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/mpirun -np 8 ${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/flux_invert.py "$ROOT" radar_support
fi
RUNTIME="$PWD/.runtime/movie"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python -m pip install --disable-pip-version-check --no-deps --target "$RUNTIME" imageio-ffmpeg==0.6.0
export PYTHONPATH="$RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/movies.py "$ROOT" "$ROOT/movie_assets"
