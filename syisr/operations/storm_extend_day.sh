#!/bin/bash
# Usage: storm_extend_day.sh   (all settings from the environment, see below)
#
# Append one day to an alternating-code storm analysis with the settings of
# the days already processed, as a chain of dependent Slurm jobs:
#
#   1. index + rejob, all-beam decode and gated fits        (ac_day_slurm.sh)
#   2. 30 min shared-composition fits: H+ height and width shared by all
#      beams in each 30 min window                          (ac_shared_slurm.sh)
#   3. multi-day H+ spline in time over the 30 min nodes    (shared_h_spline)
#   4. per-visit (L2 resolution) full-profile fits, H+ fixed from the spline
#      and the start taken from the same beam's 30 min fit  (ac_joint_slurm.sh)
#   5. refit of the tail of the previous day with the new spline (its last
#      30 min windows now have a following node) and merge, keeping the old
#      fits under joint-fits-prev-spline
#   6. covariance mode of the 30 min fits (marginal H+ uncertainty)
#   7. export of all days at 30 min and L2 resolution with uncertainties
#   8. Danzhou and Wenchang decodes and the tri-static fit of the new day
#
# Required environment:
#   AC_ROOT     Sanya alternating-code analysis root (DAY, DAY-v3all, ... dirs)
#   TRI_ROOT    tri-static root (remote decodes, fits)
#   RAW_ROOT    raw recordings root (RAW_ROOT/DAY, RAW_ROOT/DZ/DAY, RAW_ROOT/WC/DAY)
#   L2_FILE     the official L2 file of DAY (time base and gate geometry)
#   DAY         new day YYYYMMDD;  PREV_DAY  the day before it
#   SHARED_DAYS all days of the analysis, space separated (for the H+ spline
#               and the exports), e.g. "20250530 20250531 ... 20250604"
#   TAG         product tag, e.g. 20250530-0604
#   GAIN_TABLE  constant per-beam density gain table (HDF5)
#   TAIL_JOBS   comma-separated job-id prefixes of the previous day's last
#               windows to refit with the new spline
#   BIN_V3, BIN_COV, BIN_GAIN   directories with the installed binaries
#   SLURM_BIN   directory of sbatch
# Run from the syisr workspace directory (the Slurm scripts build from it),
# with the HDF5 shared library on LD_LIBRARY_PATH (inherited by the jobs).
set -euo pipefail
: "${AC_ROOT:?}" "${TRI_ROOT:?}" "${RAW_ROOT:?}" "${L2_FILE:?}" "${DAY:?}" "${PREV_DAY:?}" "${SHARED_DAYS:?}" "${TAG:?}"
: "${GAIN_TABLE:?}" "${TAIL_JOBS:?}" "${BIN_V3:?}" "${BIN_COV:?}" "${BIN_GAIN:?}" "${SLURM_BIN:?}"
R=$AC_ROOT T=$TRI_ROOT S=$SLURM_BIN d=$DAY p=$PREV_DAY
SPL=$R/h_spline_$TAG.h5
export SRUN=$S/srun SYISR_RANGE_DELAY_US=171 SYISR_MAX_ALTITUDE_KM=1400 SYISR_H_MODEL=iri_sigmoid SYISR_NO_HELIUM=1 \
  SYISR_TI_ROUGHNESS=0.03 SYISR_SPLINE_TOPSIDE=coarse SYISR_CLUTTER_MARGIN=2
mkdir -p "$R/logs" "$T/logs"
for x in $d-v3all $d-v3shared $d-v3allvisit-joint $d-v3shared-cov $p-v3allvisit-tail; do mkdir -p "$R/$x/bin" "$R/$x/logs"; done
cp "$BIN_V3"/* "$R/$d-v3all/bin/"
cp "$BIN_V3/syisr_shared" "$R/$d-v3shared/bin/"
cp "$BIN_COV/syisr_shared" "$R/$d-v3shared-cov/bin/"
for x in $d-v3allvisit-joint $p-v3allvisit-tail; do cp "$BIN_GAIN/syisr_joint" "$BIN_V3/syisr_ac" "$R/$x/bin/"; done
env | grep ^SYISR_ >"$R/$d-v3all/logs/environment.txt"
shared_roots() { for x in $SHARED_DAYS; do printf '%s ' "$R/$x-$1"; done; }
cov_list() { local s=""; for x in $SHARED_DAYS; do s="$s${s:+:}$R/$x-v3shared-cov"; done; echo "$s"; }

a=$($S/sbatch --parsable -n1 -c1 --mem=8G -t 60 -J prep$d -o "$R/logs/prep-$d-%j.out" --wrap "set -e; mkdir -p $R/$d; cp -n $R/$p/m32-reference.bc $R/$d/; [ -f $R/$d/campaign.h5 ] || $BIN_V3/syisr_ac index $RAW_ROOT/$d $R/$d/m32-reference.bc $L2_FILE $R/$d; $BIN_V3/syisr_ac rejob $R/$d $R/$d-v3all _az keep; rm -rf $R/$d-v3all/decoded $R/$d-v3all/DECODE_COMPLETE; mkdir -p $R/$d-v3all/decoded; ln -sfn $R/references $R/$d-v3all/references")
b=$($S/sbatch --parsable --export=ALL --dependency=afterok:$a --ntasks=48 --mem=150G -J fit$d -o "$R/$d-v3all/slurm-%j.out" operations/ac_day_slurm.sh "$R/$d-v3all" "$RAW_ROOT/$d" "$L2_FILE")
sh=$(SYISR_FIX_HELIUM_ZERO=1 $S/sbatch --parsable --export=ALL --dependency=afterok:$b --ntasks=32 --cpus-per-task=4 --mem=180G -J shared$d -o "$R/$d-v3shared/slurm-%j.out" operations/ac_shared_slurm.sh "$R/$d-v3all" "$R/$d-v3shared" 200)
sp=$($S/sbatch --parsable -n1 -c1 --mem=8G -t 60 --dependency=afterok:$sh -J spline$d -o "$R/logs/spline-$d-%j.out" --wrap "$BIN_V3/shared_h_spline $SPL $(shared_roots v3shared)")
pv=$($S/sbatch --parsable -n1 -c1 --mem=4G -t 30 --dependency=afterok:$b -J prepv$d -o "$R/logs/prepv-$d-%j.out" --wrap "$BIN_V3/syisr_ac rejob $R/$d-v3all $R/$d-v3allvisit _az && ln -sfn $R/references $R/$d-v3allvisit/references")
export SYISR_FIX_HELIUM_ZERO=1
j4=$(SYISR_H_SPLINE=$SPL SYISR_GAIN_TABLE=$GAIN_TABLE SYISR_BASELINE_ROOT=$R/$d-v3all SYISR_JOINT_SEED_ROOT=$R/$d-v3shared/joint-fits $S/sbatch --parsable --export=ALL --dependency=afterok:$sp:$pv --ntasks=64 --cpus-per-task=2 --mem=120G -t 72:00:00 -J visit$d -o "$R/$d-v3allvisit-joint/slurm-%j.out" operations/ac_joint_slurm.sh "$R/$d-v3allvisit" "$R/$d-v3allvisit-joint" 0 all)
j3=$(SYISR_H_SPLINE=$SPL SYISR_GAIN_TABLE=$GAIN_TABLE SYISR_BASELINE_ROOT=$R/$p-v3all SYISR_JOINT_SEED_ROOT=$R/$p-v3shared/joint-fits $S/sbatch --parsable --export=ALL --dependency=afterok:$sp --ntasks=32 --cpus-per-task=2 --mem=80G -t 12:00:00 -J tail$p -o "$R/$p-v3allvisit-tail/slurm-%j.out" operations/ac_joint_slurm.sh "$R/$p-v3allvisit" "$R/$p-v3allvisit-tail" 0 "$TAIL_JOBS")
mg=$($S/sbatch --parsable -n1 -c1 --mem=4G -t 30 --dependency=afterok:$j3 -J merge$p -o "$R/logs/merge-$p-%j.out" --wrap "set -e; J=$R/$p-v3allvisit-joint/joint-fits; B=$R/$p-v3allvisit-joint/joint-fits-prev-spline; mkdir -p \$B; for f in $R/$p-v3allvisit-tail/joint-fits/*.h5; do n=\$(basename \$f); [ -f \$J/\$n ] && cp -n \$J/\$n \$B/; cp \$f \$J/\$n; done; ls \$B | wc -l")
cv=$(SYISR_SHARED_COVARIANCE_ONLY=1 SYISR_JOINT_SEED_ROOT=$R/$d-v3shared/joint-fits $S/sbatch --parsable --export=ALL --dependency=afterok:$sh --ntasks=12 --cpus-per-task=4 --mem=72G -t 4:00:00 -J cov$d -o "$R/$d-v3shared-cov/slurm-%j.out" operations/ac_shared_slurm.sh "$R/$d-v3all" "$R/$d-v3shared-cov" 1)
mkdir -p "$R/storm-maps"
ex=$($S/sbatch --parsable -n1 -c4 --mem=32G -t 2:00:00 --dependency=afterok:$cv:$j4:$mg -J export$TAG -o "$R/logs/export-$TAG-%j.out" --wrap "set -e; export SYISR_GAIN_TABLE=$GAIN_TABLE; cd $R/storm-maps; $BIN_COV/export_joint_beams syisr_ac_fullprofile_allbeams_30min_sigma_$TAG.h5 $SPL $(shared_roots v3shared-cov); SYISR_SHARED_COV_ROOTS=$(cov_list) $BIN_COV/export_joint_beams syisr_ac_fullprofile_allbeams_l2_sigma_$TAG.h5 $SPL $(shared_roots v3allvisit-joint)")
ref=$R/$p-v3allvisit/m32-reference.bc
dz=$($S/sbatch --parsable -n1 -c32 --mem=64G -t 12:00:00 -J dz$d -o "$T/logs/dz-$d-%j.out" operations/tristatic_decode.sh DZ $d "$RAW_ROOT" "$T" "$ref" "$BIN_V3/syisr_ac")
wc=$($S/sbatch --parsable -n1 -c32 --mem=64G -t 12:00:00 -J wc$d -o "$T/logs/wc-$d-%j.out" operations/tristatic_decode.sh WC $d "$RAW_ROOT" "$T" "$ref" "$BIN_V3/syisr_ac")
tf=$($S/sbatch --parsable --dependency=afterok:$j4:$dz:$wc -J tri$d -o "$T/logs/fit-$d-%j.out" operations/tristatic_fit_day.sh $d 1.0 "$R" "$T")
echo "prep $a fit $b shared $sh spline $sp prepv $pv visit $j4 tail $j3 merge $mg cov $cv export $ex dz $dz wc $wc trifit $tf" | tee "$R/logs/extend-$d.txt"
# Note: the 30 min window that starts at 00:00 UTC after the last recording
# can hold only a few spill-over seconds. If the shared or covariance step
# fails on it ("no supported beams"), check that all windows of DAY exist in
# shared-windows, record the boundary window, mark the root COMPLETE and
# release the dependent jobs.
