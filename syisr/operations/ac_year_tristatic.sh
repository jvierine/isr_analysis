#!/bin/bash
# Run from the year workspace after the Sanya visit fits exist. Remote delay
# is applied to total travel time during the fit, never during remote decode.
set -euo pipefail
source "${1:?year configuration}"
day=${2:?observation day}
out=$YEAR_ROOT/tristatic/$day
mkdir -p "$out"
exec 8>"$out/run.lock"
flock 8
[[ ! -e "$out/COMPLETE" && ! -e "$out/NO_REMOTE" ]] || exit 0
[[ -f "$YEAR_ROOT/$day-v3allvisit-joint/COMPLETE" ]]
# A verified experiment calibration can override the campaign defaults.
calibration=${TRI_CALIBRATION_DIR:-$YEAR_ROOT/tristatic-calibration}/$day.env
if [[ -f "$calibration" ]]; then source "$calibration"; fi
: "${TRI_BIN:?tristatic executable}" "${TRI_STEER:?pointing-table to carrier frequency ratio}"
: "${TRI_DELAYS_US:?DZ,WC total delays}" "${TRI_TIMING_STATUS:?timing provenance}"
export TRI_TIMING_STATUS
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$HDF5_DIR/lib:${LD_LIBRARY_PATH:-}"
published=$YEAR_ROOT/exports/tristatic/${day:0:6}
mkdir -p "$published"
for station in DZ WC; do
  [[ -d "$RAW_ROOT/$station" && -r "$RAW_ROOT/$station" ]] || exit 1
done
for station in DZ WC; do
  if [[ ! -d "$RAW_ROOT/$station/$day" ]]; then
    echo "No $station recording directory for $day" >"$out/NO_REMOTE"
    ln -sfn "$out/NO_REMOTE" "$published/$day.no-remote"
    exit 0
  fi
done
for station in DZ WC; do
  raw=$RAW_ROOT/$station/$day
  site=$out/$station-$day
  mkdir -p "$site"
  if [[ ! -s "$site/campaign.h5" ]]; then
    # Remote recordings retain the receiver's native delay grid.
    # Select only files whose first header matches the supported AC mode.
    mkdir -p "$site/raw"
    for f in "$raw"/*; do
      [[ -f "$f" ]] || continue
      # GNU od reads only the header, little endian on the acquisition cluster.
      read -ra bytes <<<"$(od -An -v -tu1 -N1024 -w1024 "$f")"
      if [[ ${#bytes[@]} == 1024 && ${bytes[0]} == 85 && ${bytes[1]} == 85 && ${bytes[2]} == 170 && ${bytes[3]} == 170 && ${bytes[36]} == 49 && ${bytes[936]} == 51 && ${bytes[937]} == 0 && ${bytes[768]} == 54 && ${bytes[769]} == 5 && ${bytes[770]} == 0 && ${bytes[771]} == 0 && ${bytes[988]} == 128 && ${bytes[989]} == 2 ]]; then
        ln -sfn "$f" "$site/raw/${f##*/}"
      fi
    done
    cp "$WORKSPACE/m32-reference.bc" "$site/"
    "$BIN/syisr_ac" index "$site/raw" "$site/m32-reference.bc" none "$site"
  fi
  if [[ ! -f "$site/DECODE_COMPLETE" ]]; then
    SYISR_NATIVE_GATES=1 SYISR_RANGE_DELAY_US=0 SYISR_MAX_ALTITUDE_KM=1500 "$BIN/syisr_ac" decode "$site" "$RAYON_NUM_THREADS" >"$site/decode.log" 2>&1
  fi
  compgen -G "$site/decoded/*.h5" >/dev/null || { echo "No decoded dwells in $site" >&2; exit 1; }
done
dz=$out/DZ-$day
wc=$out/WC-$day
# An echo-peak offset also responds to plasma gradients. Save the per-dwell
# measurements for timing checks without treating their median as a clock.
"$TRI_BIN" calibrate "$out/echo-delay.pending.h5" "$TRI_STEER" "$dz" "$wc" >"$out/echo-delay.log" 2>&1
mv "$out/echo-delay.pending.h5" "$out/echo-delay.h5"
printf 'steering_scale=%s\nremote_total_delays_us=%s\ntiming_status=%s\n' "$TRI_STEER" "$TRI_DELAYS_US" "$TRI_TIMING_STATUS" >"$out/geometry.txt"
export TRISTATIC_VERBOSE=1
"$TRI_BIN" fit "$out/joint-fit.pending.h5" "$TRI_STEER" "$TRI_DELAYS_US" \
  "$YEAR_ROOT/$day-v3allvisit" "$YEAR_ROOT/$day-v3allvisit-joint" "$dz" "$wc" 40 40 0 >"$out/fit.log" 2>&1
mv "$out/joint-fit.pending.h5" "$out/joint-fit.h5"
ln -sfn "$out" "$published/$day"
touch "$out/COMPLETE"
