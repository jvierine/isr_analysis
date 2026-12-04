#!/bin/bash
# Pulse-to-pulse range-Doppler spectra for the 2025 single-beam D-region days.
#   sbatch run_rd.slurm OUTROOT [DAY...]
#SBATCH --job-name=dregion-rd
#SBATCH --nodelist=node03
#SBATCH --cpus-per-task=48
#SBATCH --time=06:00:00
#SBATCH --output=dregion-rd-%j.log
set -euo pipefail
export PATH=${SLURM_BIN:-/usr/bin}:$HOME/.cargo/bin:$PATH
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-48}
out=${1:?OUTROOT}; shift
days=${*:-20251211 20251202 20251201}
# sbatch runs a spooled copy of this script; submit from syisr/dregion.
cd "${SLURM_SUBMIT_DIR:?submit from syisr/dregion}"
test -f Cargo.toml
cargo build -q --release --offline --locked --bin syisr-dregion-rd
mkdir -p "$out"
git rev-parse HEAD >"$out/code-commit.txt"
for day in $days; do
  case $day in
    20251211) args="--pw 26 --gate-us 2" ;;   # 13-bit Barker, 2 us baud, 1 ms IPP
    20251202) args="--pw 20 --gate-us 10" ;;  # 20 us uncoded, 1 ms IPP
    20251201) args="--pw 65 --gate-us 5" ;;   # 13-bit Barker, 5 us baud, 1.625 ms IPP
    *) echo "no settings for $day"; exit 1 ;;
  esac
  files=$(ls ${DATA_ROOT:?set DATA_ROOT}/L0/2025/Dregion/$day/SY_*.dat1-1-* | sort -t- -k1,1 -k3,3n)
  ./target/release/syisr-dregion-rd "$out/rd-$day-5min.h5" $args --nfft 32 --avg 300 \
    --clean-from 40 --noise 30 50 --thresh 6 $files 2>"$out/rd-$day.log"
  tail -1 "$out/rd-$day.log"
done
