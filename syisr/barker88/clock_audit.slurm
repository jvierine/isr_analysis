#!/bin/bash
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --job-name=bk88-clock
set -euo pipefail
cd "${1:?source checkout}"
${CONDA_ROOT:-/opt/conda}/envs/py311/bin/python barker88/clock_audit.py
