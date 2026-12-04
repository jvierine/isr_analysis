#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --job-name=epb-background-gains
set -euo pipefail
code=${1:?code};root=${2:?root};geometry=${3:?geometry}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
${CONDA_ROOT:-/opt/conda}/bin/conda run -n base python "$code/syisr/lfm_epb/coherent_evidence/fit_background_gains.py" "$root" "$geometry"
${CONDA_ROOT:-/opt/conda}/bin/conda run -n base python "$code/syisr/lfm_epb/coherent_evidence/verify_background_gains.py" "$root/background_equalized.h5"
touch "$root/BACKGROUND_GAINS_COMPLETE"
