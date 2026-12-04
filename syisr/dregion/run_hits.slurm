#!/bin/bash
# Hard-target detections (satellites, meteors) for range calibration.
#   sbatch run_hits.slurm OUTROOT [DAY...]   (submit from syisr/dregion)
#SBATCH --job-name=dregion-hits
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --output=dregion-hits-%j.log
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$HOME/.cargo/bin:$PATH
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
out=${1:?OUTROOT}; shift
days=${*:-20251201}
cd "${SLURM_SUBMIT_DIR:?submit from syisr/dregion}"
test -f Cargo.toml
cargo build -q --release --offline --locked --bin syisr-dregion-hits
mkdir -p "$out"
git rev-parse HEAD >"$out/code-commit.txt"
for day in $days; do
  case $day in
    20251211) pw=26 ;;
    20251202) pw=20 ;;
    20251201) pw=65 ;;
    *) echo "no settings for $day"; exit 1 ;;
  esac
  files=$(ls ${DATA_ROOT:?set DATA_ROOT}/L0/2025/Dregion/$day/SY_*.dat1-1-* | sort -t- -k1,1 -k3,3n)
  ./target/release/syisr-dregion-hits "$out/hits-$day.h5" --pw $pw $files 2>"$out/hits-$day.log"
  tail -1 "$out/hits-$day.log"
done
