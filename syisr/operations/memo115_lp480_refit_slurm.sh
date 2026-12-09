#!/usr/bin/env bash
# Refit one LP480 day from its screened inputs with the daily production fit
# settings (lp480_daily_slurm.sh), optionally without the velocity curvature prior.
# sbatch -n16 -c4 SCRIPT CODE BASE_DAY PREVIOUS_DAY OUTPUT VARIANT
#   BASE_DAY      finished daily run whose input/ is reused (screened products,
#                 background, calibration, references)
#   PREVIOUS_DAY  finished daily run of the day before (temporal context)
#   VARIANT       prior    : production settings
#                 noprior  : same, with SYISR_LP480_NO_VELOCITY_CURVATURE=1
# Both variants build the same commit so that only the velocity prior differs.
set -euo pipefail
code=${1:?code}; base=${2:?base day}; previous=${3:?previous day}; root=${4:?output}; variant=${5:?variant}
export PATH=${SLURM_BIN:-/usr/bin}:$HOME/.cargo/bin:$PATH
export LC_ALL=C LANG=C OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS=-C\ link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib
export RANKS=${SLURM_NTASKS:?} RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:?}
export SYISR_LP480_TOP_KM=1800 SYISR_LP480_PROFILE_CURVATURE=1 SYISR_TOPSIDE_TEMPERATURE_SLOPE=1
export SYISR_LP480_H_TIME_SIGMA=0.1 SYISR_LP480_H_NEIGHBOR_START=1
export SYISR_MULTISTART=1
export SYISR_INITIAL_PROFILE_DIR=$previous/final SYISR_NEAREST_INITIAL_PROFILE=1 SYISR_FIXED_TIME_CONTEXT=$previous/final
unset SYISR_LP480_PULSE_COVARIANCE SYISR_LBFGS SYISR_DIAGONAL_STEP SYISR_LP480_LATEST_FIRST
case $variant in
 prior) unset SYISR_LP480_NO_VELOCITY_CURVATURE ;;
 noprior) export SYISR_LP480_NO_VELOCITY_CURVATURE=1 ;;
 *) echo "variant must be prior or noprior" >&2; exit 2 ;;
esac
test -f "$base/COMPLETE" && test -f "$previous/COMPLETE"
test ! -f "$root/COMPLETE" || exit 0
mkdir -p "$root"/{logs,bin}
exec 8>"$root/refit.lock"
flock -n 8
trap 'date -u >"$root/FAILED"' ERR
ln -sfn "$(readlink -f "$base/input")" "$root/input"
cd "$code"
git rev-parse HEAD >"$root/code-commit.txt"
CARGO_BUILD_JOBS=4 cargo build --release --locked --offline --manifest-path syisr/Cargo.toml --bin syisr_lp480 >"$root/logs/build.log" 2>&1
cp syisr/target/release/syisr_lp480 "$root/bin/"
bin=$root/bin/syisr_lp480
sha256sum "$bin" >"$root/binary-sha256.txt"
env | grep '^SYISR_' | sort >"$root/environment.txt"
bash syisr/operations/lp480_controller.sh "$root" "$bin" >"$root/logs/controller.log" 2>&1
"$bin" snapshot "$root/final" "$root/snapshot" >"$root/logs/snapshot.log" 2>&1
date -u >"$root/REFIT_COMPLETE"
