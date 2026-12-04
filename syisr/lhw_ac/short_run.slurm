#!/usr/bin/env bash
# Short five-beam alternating-code recording -> per-beam and joined movies.
#   sbatch --nodelist=node01 short_run.slurm ROOT RAW_DIR PREFIX CALIBRATION.h5 [BLOCK_S] [WINDOW_MIN] [FPS]
# ROOT/source must be a Git checkout of isr_analysis. Raw data and products stay outside Git.
# Steps: decode BLOCK_S blocks, add partial-pulse gates, export WINDOW_MIN windows stepped
# by BLOCK_S plus one whole-recording integration, cut beams with header pointing, render.
#SBATCH --job-name=lhw-short
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=03:00:00
set -euo pipefail
root=${1:?run root}; raw=${2:?raw directory}; prefix=${3:?file prefix}; cal=${4:?satellite calibration HDF5}
block=${5:-60}; window=${6:-5}; fps=${7:-2}
export PATH=${FFMPEG_DIR:-/usr/bin}:${SLURM_BIN:-/usr/bin}:$HOME/texlive/bin/x86_64-linux:$HOME/.cargo/bin:${CONDA_ROOT:-/opt/conda}/bin:$PATH
export LC_ALL=C LANG=C OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=8
export HDF5_DIR=${CONDA_ROOT:-/opt/conda} RUSTFLAGS="-C target-cpu=native -C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
export SYISR_LHW_BLOCK_S=$block SOURCE_GIT_COMMIT=$(cd "$root/source" && git rev-parse HEAD)
mkdir -p "$root"/{logs,bin,full}
trap 'date -u >"$root/FAILED"' ERR
src="$root/source/syisr/lhw_ac"
cd "$root/source"
cargo build --release --locked --offline --manifest-path syisr/lhw_ac/Cargo.toml --bin process >"$root/logs/build.log" 2>&1
cargo test --release --locked --offline --manifest-path syisr/lhw_ac/Cargo.toml --lib >"$root/logs/tests.log" 2>&1
cargo build --release --locked --offline --manifest-path syisr/lhw_ac/plot/Cargo.toml --bin composite >"$root/logs/plot-build.log" 2>&1
cp syisr/lhw_ac/target/release/process syisr/lhw_ac/plot/target/release/composite "$root/bin/"
ln -sfn ../source "$root/full/source"
[[ -f $root/full/index.h5 ]] || "$root/bin/process" index "$raw" "$prefix" "$root/full/index.h5" >"$root/logs/index.log" 2>&1
srun --mpi=none --cpu-bind=cores --kill-on-bad-exit=1 "$root/bin/process" worker "$root/full/index.h5" syisr/m32-reference.bc "$root/full/blocks" >"$root/logs/decode.log" 2>&1
cd "$src"
srun --mpi=none --kill-on-bad-exit=1 python partial_voltage.py "$root/full" "$root/blocks" 32 >"$root/logs/partial.log" 2>&1
python prepare_geometry.py "$root/full/index.h5" "$root/beam-geometry.h5" >"$root/logs/geometry.log"
nblocks=$(ls "$root/blocks" | grep -c '^[0-9]\{4\}\.h5$')
total=$(python -c "print($nblocks*$block/60)")
python export_movie.py "$root/blocks" "$root/beam-geometry.h5" "$root/spectra.h5" --integration-minutes "$window" --range-gates 4 >"$root/logs/export.log"
python export_movie.py "$root/blocks" "$root/beam-geometry.h5" "$root/spectra-all.h5" --integration-minutes "$total" --range-gates 4 >"$root/logs/export-all.log"
for kind in movie all; do
 input=$root/spectra.h5; [[ $kind == all ]] && input=$root/spectra-all.h5
 python prepare_beam_movies.py "$input" "$root/beams-$kind" --satellite-calibration "$cal" --pointing-model header >"$root/logs/beams-$kind.log"
 for alt in 150 200 250 300 350; do
  "$root/bin/composite" "$root/beams-$kind/beam-${alt}km.h5" "$root/beams-$kind/syisr-ac-${alt}km.mp4" "$fps" >"$root/logs/render-$kind-$alt.log" 2>&1 &
 done
 wait
done
mkdir -p "$root/qa"
: >"$root/concat.txt"
for alt in 150 200 250 300 350; do
 printf "file '%s'\n" "$root/beams-movie/syisr-ac-${alt}km.mp4" >>"$root/concat.txt"
 ffmpeg -v error -y -i "$root/beams-all/syisr-ac-${alt}km.mp4" -frames:v 1 "$root/qa/all-${alt}km.png"
done
ffmpeg -v error -y -f concat -safe 0 -i "$root/concat.txt" -c copy -movflags +faststart "$root/syisr-lhw-ac-all-beams.mp4"
ffmpeg -v error -progress "$root/logs/decode-all.txt" -i "$root/syisr-lhw-ac-all-beams.mp4" -f null -
date -u >"$root/COMPLETE"
