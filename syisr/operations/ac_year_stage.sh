#!/bin/bash
# Usage: sbatch [resources] ac_year_stage.sh CONFIG STAGE DAY|MONTH
# One stage of the year-long alternating-code analysis, submitted by
# ac_year_controller.sh from the workspace directory. STAGE is
#   fit     AC-only raw links, index against the day's official L2 file,
#           all-beam rejob, decode and gated fits      (ac_day_slurm.sh)
#   shared  30 min shared-composition fits             (ac_shared_slurm.sh)
#   cov     covariance of the 30 min fits              (ac_shared_slurm.sh)
#   visit   H+ spline from the day and its neighbours, then per-visit
#           (L2 resolution) full-profile fits          (ac_joint_slurm.sh)
#   export  monthly 30 min and L2-resolution exports with uncertainties
# The settings are those of the June 2025 storm analysis, with one change:
# no constant per-beam gain table. Every profile keeps the density gain of
# its own match to the official L2 profile (300-450 km), and neighbouring
# fits of the same beam within +-1 h when that match fails.
# CONFIG defines YEAR_ROOT RAW_ROOT L2_DIR BIN PYTHON SLURM_BIN WORKSPACE.
set -euo pipefail
source "${1:?config}"
stage=${2:?stage}
d=${3:?day or month}
R=$YEAR_ROOT
export SRUN=$SLURM_BIN/srun SYISR_RANGE_DELAY_US=171 SYISR_MAX_ALTITUDE_KM=1400 SYISR_H_MODEL=iri_sigmoid \
  SYISR_NO_HELIUM=1 SYISR_TI_ROUGHNESS=0.03 SYISR_SPLINE_TOPSIDE=coarse SYISR_CLUTTER_MARGIN=2
unset SYISR_GAIN_TABLE
cd "$WORKSPACE"
day_shift() { date -u -d "$1 $2 day" +%Y%m%d; }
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
  cp -n "$BIN"/syisr_ac "$BIN"/syisr-progress-plot "$o/bin/"
  ln -sfn "$R/references" "$o/references"
  env | grep ^SYISR_ >"$o/logs/environment.txt"
  echo "$l2" >"$o/logs/l2-file.txt"
  exec bash operations/ac_day_slurm.sh "$o" "$R/raw/$d" "$l2"
  ;;
shared)
  o=$R/$d-v3shared
  mkdir -p "$o/bin"; cp -n "$BIN/syisr_shared" "$o/bin/"
  export SYISR_FIX_HELIUM_ZERO=1
  exec bash operations/ac_shared_slurm.sh "$R/$d-v3all" "$o" 200
  ;;
cov)
  o=$R/$d-v3shared-cov
  mkdir -p "$o/bin"; cp -n "$BIN/syisr_shared" "$o/bin/"
  export SYISR_FIX_HELIUM_ZERO=1 SYISR_SHARED_COVARIANCE_ONLY=1 SYISR_JOINT_SEED_ROOT=$R/$d-v3shared/joint-fits
  exec bash operations/ac_shared_slurm.sh "$R/$d-v3all" "$o" 1
  ;;
visit)
  v=$R/$d-v3allvisit o=$R/$d-v3allvisit-joint
  [ -f "$v/campaign.h5" ] || "$BIN/syisr_ac" rejob "$R/$d-v3all" "$v" _az
  ln -sfn "$R/references" "$v/references"
  roots=()
  for x in $(day_shift "$d" -1) "$d" $(day_shift "$d" 1); do
    [ -f "$R/$x-v3shared/COMPLETE" ] && roots+=("$R/$x-v3shared")
  done
  mkdir -p "$R/splines" "$o/bin"
  "$BIN/shared_h_spline" "$R/splines/$d.h5" "${roots[@]}" >"$R/splines/$d.log" 2>&1
  cp -n "$BIN/syisr_joint" "$BIN/syisr_ac" "$o/bin/"
  export SYISR_FIX_HELIUM_ZERO=1 SYISR_H_SPLINE=$R/splines/$d.h5 SYISR_BASELINE_ROOT=$R/$d-v3all \
    SYISR_JOINT_SEED_ROOT=$R/$d-v3shared/joint-fits
  bash operations/ac_joint_slurm.sh "$v" "$o" 0 all
  # A day whose visits all failed is not finished.
  n=$(ls "$o/joint-fits" | grep -c '\.h5$' || true)
  [ "$n" -gt 0 ] || { rm -f "$o/COMPLETE"; echo "no visit fits"; exit 1; }
  ;;
export)
  # d is YYYYMM: every finished day of the month.
  mkdir -p "$R/exports"; cd "$R/exports"
  shared=() cov=() visit=() covlist=""
  for x in $(ls -d "$R"/"$d"??-v3allvisit-joint 2>/dev/null | sed 's|.*/||; s|-.*||'); do
    [ -f "$R/$x-v3allvisit-joint/COMPLETE" ] && [ -f "$R/$x-v3shared-cov/COMPLETE" ] || continue
    shared+=("$R/$x-v3shared"); cov+=("$R/$x-v3shared-cov"); visit+=("$R/$x-v3allvisit-joint")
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
