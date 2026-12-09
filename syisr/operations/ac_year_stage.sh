#!/bin/bash
# Usage: sbatch [resources] ac_year_stage.sh CONFIG STAGE DAY|MONTH
# One stage of the year-long alternating-code analysis, submitted by
# ac_year_controller.sh from the workspace directory. STAGE is
#   fit     AC-only raw links, index against the day's official L2 file,
#           all-beam rejob, decode and gated fits      (ac_day_slurm.sh)
#   shared  30 min shared-composition fits             (ac_shared_slurm.sh)
#   smooth  second 30 min sweep: temporal H+ prior from the shared sweep's
#           neighbouring windows, restarted from their mean transition where
#           a window departs from it (the 30 min topside product)
#   cov     covariance of the 30 min fits              (ac_shared_slurm.sh)
#   visit   H+ spline from the day and its neighbours, then per-visit
#           (L2 resolution) full-profile fits          (ac_joint_slurm.sh)
#   tri     joint Sanya/Danzhou/Wenchang fits of overlapping common volumes
#   export  monthly 30 min and L2-resolution exports with uncertainties
# The settings are those of the June 2025 storm analysis, with these changes:
# a log Ne roughness prior (SYISR_NE_ROUGHNESS=0.3, against knot-to-knot
# density alternation in short visits), the per-cycle coherent echo screen
# (default on), the smooth second 30 min sweep, and no constant per-beam gain
# table. Every profile keeps the density gain of
# its own match to the official L2 profile (300-450 km), and neighbouring
# fits of the same beam within +-1 h when that match fails.
# CONFIG defines YEAR_ROOT RAW_ROOT L2_DIR BIN PYTHON SLURM_BIN WORKSPACE.
set -euo pipefail
source "${1:?config}"
stage=${2:?stage}
d=${3:?day or month}
R=$YEAR_ROOT
export SRUN=$SLURM_BIN/srun SYISR_RANGE_DELAY_US=171 SYISR_MAX_ALTITUDE_KM=1400 SYISR_H_MODEL=iri_sigmoid \
  SYISR_NO_HELIUM=1 SYISR_TI_ROUGHNESS=0.03 SYISR_NE_ROUGHNESS=0.3 SYISR_SPLINE_TOPSIDE=coarse SYISR_CLUTTER_MARGIN=2
unset SYISR_GAIN_TABLE
cd "$WORKSPACE"
day_shift() { date -u -d "$1 $2 day" +%Y%m%d; }
# Current binaries into a stage directory (a retry must not keep stale ones).
binaries() { local o=$1; shift; mkdir -p "$o/bin"
  for b in "$@"; do cp "$BIN/$b" "$o/bin/.$b.new" && mv -f "$o/bin/.$b.new" "$o/bin/$b"; done; }
# Shared windows whose every beam has too few code cycles, no fitted gated
# baseline or no supported electron response (partial windows at the ends
# of a recording) cannot be
# fitted. Such failures leave the day complete; any other failure does not.
shared_run() { # OUT MAX_ITER [PREVIOUS_SWEEP]
  local o=$1 maxiter=$2 previous=${3:-none} f rest
  # Finished windows are skipped; failure records of earlier attempts are stale.
  rm -f "$o"/failures/*.txt
  bash operations/ac_shared_slurm.sh "$R/$d-v3all" "$o" "$maxiter" "$previous" && return 0
  # Only a run that ended with failed windows, each with a failure record.
  local n; n=$(ls "$o"/failures/*.txt 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || return 1
  [ "$(awk '/^Error: [0-9]+ shared windows failed$/ {s += $2} END {print s + 0}' "$o/logs/shared.log")" -eq "$n" ] || return 1
  [ "$(grep -c '^Error: ' "$o/logs/shared.log")" -eq "$(grep -c '^Error: [0-9]* shared windows failed$' "$o/logs/shared.log")" ] || return 1
  for f in "$o"/failures/*.txt; do
    rest=$(sed -e 's/"reason": String("insufficient code-cycle blocks for profile")//g' \
      -e 's/"reason": String("collisionless electron response is not validated[^"]*")//g' \
      -e 's/"reason": String("baseline gated fit has no fitted gates")//g' \
      -e 's/"reason": String("No empirical density gain for this profile or its neighbours")//g' "$f")
    case $rest in "no supported beams:"*) case $rest in *'"reason"'*) return 1 ;; esac ;; *) return 1 ;; esac
  done
  ls "$o"/failures/*.txt >"$o/logs/unfittable-windows.txt"
  touch "$o/COMPLETE"
}
case $stage in
fit)
  l2=$(ls "$L2_DIR"/*_DAY_"$d"000000_*_AC_*.h5 | head -1)
  o=$R/$d-v3all
  mkdir -p "$R/$d" "$o/bin" "$o/logs" "$o/decoded"
  if [ ! -f "$R/$d/campaign.h5" ]; then
    "$PYTHON" operations/ac_raw_filter.py "$RAW_ROOT/$d" "$R/raw/$d"
    "$BIN/syisr_ac" index "$R/raw/$d" "$WORKSPACE/m32-reference.bc" "$l2" "$R/$d" >"$R/$d/index.log" 2>&1
  fi
  [ -f "$o/campaign.h5" ] || "$BIN/syisr_ac" rejob "$R/$d" "$o" _az keep
  binaries "$o" syisr_ac syisr-progress-plot
  ln -sfn "$R/references" "$o/references"
  env | grep ^SYISR_ >"$o/logs/environment.txt"
  echo "$l2" >"$o/logs/l2-file.txt"
  exec bash operations/ac_day_slurm.sh "$o" "$R/raw/$d" "$l2"
  ;;
shared)
  o=$R/$d-v3shared
  binaries "$o" syisr_shared
  export SYISR_FIX_HELIUM_ZERO=1
  shared_run "$o" 200
  ;;
smooth)
  o=$R/$d-v3smooth
  binaries "$o" syisr_shared
  export SYISR_FIX_HELIUM_ZERO=1
  shared_run "$o" 200 "$R/$d-v3shared"
  ;;
cov)
  o=$R/$d-v3shared-cov
  binaries "$o" syisr_shared
  export SYISR_FIX_HELIUM_ZERO=1 SYISR_SHARED_COVARIANCE_ONLY=1 SYISR_JOINT_SEED_ROOT=$R/$d-v3smooth/joint-fits
  shared_run "$o" 1
  ;;
visit)
  v=$R/$d-v3allvisit o=$R/$d-v3allvisit-joint
  [ -f "$v/campaign.h5" ] || "$BIN/syisr_ac" rejob "$R/$d-v3all" "$v" _az
  ln -sfn "$R/references" "$v/references"
  roots=()
  for x in $(day_shift "$d" -1) "$d" $(day_shift "$d" 1); do
    [ -f "$R/$x-v3smooth/COMPLETE" ] && roots+=("$R/$x-v3smooth")
  done
  mkdir -p "$R/splines" "$o/bin"
  "$BIN/shared_h_spline" "$R/splines/$d.h5" "${roots[@]}" >"$R/splines/$d.log" 2>&1
  binaries "$o" syisr_joint syisr_ac
  export SYISR_FIX_HELIUM_ZERO=1 SYISR_H_SPLINE=$R/splines/$d.h5 SYISR_BASELINE_ROOT=$R/$d-v3all \
    SYISR_JOINT_SEED_ROOT=$R/$d-v3smooth/joint-fits
  bash operations/ac_joint_slurm.sh "$v" "$o" 0 all
  # A day whose visits all failed is not finished.
  n=$(ls "$o/joint-fits" | grep -c '\.h5$' || true)
  [ "$n" -gt 0 ] || { rm -f "$o/COMPLETE"; echo "no visit fits"; exit 1; }
  ;;
tri)
  exec bash operations/ac_year_tristatic.sh "$1" "$d"
  ;;
export)
  # d is YYYYMM: every finished day of the month.
  mkdir -p "$R/exports"; cd "$R/exports"
  shared=() cov=() visit=() covlist=""
  for x in $(ls -d "$R"/"$d"??-v3allvisit-joint 2>/dev/null | sed 's|.*/||; s|-.*||'); do
    [ -f "$R/$x-v3allvisit-joint/COMPLETE" ] && [ -f "$R/$x-v3shared-cov/COMPLETE" ] || continue
    shared+=("$R/$x-v3smooth"); cov+=("$R/$x-v3shared-cov"); visit+=("$R/$x-v3allvisit-joint")
    covlist="$covlist${covlist:+:}$R/$x-v3shared-cov"
  done
  [ ${#visit[@]} -gt 0 ] || { echo "no finished days in $d"; exit 1; }
  spl=$R/exports/h_spline_$d.h5
  "$BIN/shared_h_spline" "$spl" "${shared[@]}"
  "$BIN/export_joint_beams" "syisr_ac_fullprofile_allbeams_30min_sigma_$d.pending.h5" "$spl" "${cov[@]}"
  SYISR_SHARED_COV_ROOTS=$covlist "$BIN/export_joint_beams" "syisr_ac_fullprofile_allbeams_l2_sigma_$d.pending.h5" "$spl" "${visit[@]}"
  mv "syisr_ac_fullprofile_allbeams_30min_sigma_$d.pending.h5" "syisr_ac_fullprofile_allbeams_30min_sigma_$d.h5"
  mv "syisr_ac_fullprofile_allbeams_l2_sigma_$d.pending.h5" "syisr_ac_fullprofile_allbeams_l2_sigma_$d.h5"
  echo "${#visit[@]}" >"$R/exports/$d.COMPLETE"
  ;;
*) echo "unknown stage $stage"; exit 2 ;;
esac
