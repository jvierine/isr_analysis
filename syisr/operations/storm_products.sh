#!/bin/bash
# Usage: storm_products.sh WORK_DIR TAG SPAN_START SPAN_DAYS "SPAN LABEL" CV_KM [L2_FILE...]
#
# Plots, event parameter file and zip package of a storm analysis from
# finished products (no reprocessing). WORK_DIR must contain
#   syisr_ac_fullprofile_allbeams_{l2,30min}_sigma_TAG.h5  (storm_extend_day.sh export)
#   storm_l2_TAG.h5        storm_joint product of the zenith per-visit fits
#                          (zenith map figures are made where those fits are)
#   fit_YYYYMMDD_s1.0.h5   tri-static fits (tristatic_fit_day.sh), one per day
#   window_check.{png,svg} optional tristatic_window_check figure
#   tristatic_acf_no_signal_examples.{png,svg}  optional ACF figure
#   README.txt             optional package README
# CV_KM is "centre,low,high" of the tri-static common volume and its echo
# window, drawn on the zenith map. L2_FILE... are the official L2 files of the
# span for the L2 comparison. Output: WORK_DIR/pkg/syisr_storm_TAG and
# WORK_DIR/syisr_storm_TAG.zip. Binaries come from the plots crate.
set -euo pipefail
w=${1:?work dir}; tag=${2:?tag}; start=${3:?span start YYYYMMDD}; days=${4:?span days}
label=${5:?span label}; cv=${6:?common volume km}; shift 6
here=$(cd "$(dirname "$0")/../plots" && pwd)
(cd "$here" && cargo build --release --bin tristatic_series --bin allbeams_maps --bin compare_joint_l2 --bin storm_event >/dev/null)
b=$here/target/release
cd "$w"
P=pkg/syisr_storm_$tag
mkdir -p "$P/data" "$P/plots"
l2=syisr_ac_fullprofile_allbeams_l2_sigma_$tag.h5
m30=syisr_ac_fullprofile_allbeams_30min_sigma_$tag.h5
# Tri-static common-volume series: one beam cycle (660 s) and 30 min.
for bin in 660 1800; do
  "$b/tristatic_series" "syisr_tristatic_storm_${tag}_${bin}s" "$start" "$days" $bin "$l2" fit_*_s1.0.h5 >/dev/null
done
# All-beam value and one-sigma maps at L2 (720 s cells) and 30 min.
for r in l2:720 30min:1800; do
  n=${r%%:*}; c=${r##*:}
  "$b/allbeams_maps" "syisr_ac_fullprofile_allbeams_${n}_sigma_$tag.h5" "maps_$n" "$start" "$days" "$c"
  ALLBEAMS_SIGMA=1 "$b/allbeams_maps" "syisr_ac_fullprofile_allbeams_${n}_sigma_$tag.h5" "maps_$n" "$start" "$days" "$c"
done
# Zenith comparison with the official L2 fits.
if [ $# -gt 0 ] && [ -f "storm_l2_$tag.h5" ]; then
  "$b/compare_joint_l2" "storm_l2_$tag.h5" "cmp_l2_$tag" 90 "$@"
fi
"$b/storm_event" "syisr_storm_${tag}_parameters.h5" "$label" "syisr_tristatic_storm_${tag}_660s.h5" \
  "syisr_tristatic_storm_${tag}_1800s.h5" "$l2" "$m30"
cp "syisr_storm_${tag}_parameters.h5" "$P/data/"
for e in png svg; do
  cp "syisr_tristatic_storm_${tag}_660s.$e" "$P/plots/tristatic_l2.$e"
  cp "syisr_tristatic_storm_${tag}_1800s.$e" "$P/plots/tristatic_30min.$e"
  for f in maps_l2_* maps_30min_*; do
    case $f in *.$e) cp "$f" "$P/plots/allbeams_${f#maps_}" ;; esac
  done
  for k in maps:difference_maps profiles:difference_profiles side:side_by_side; do
    [ -f "cmp_l2_${tag}_${k%%:*}.$e" ] && cp "cmp_l2_${tag}_${k%%:*}.$e" "$P/plots/l2_comparison_${k#*:}.$e"
  done
  [ -f "storm_l2_$tag.$e" ] && cp "storm_l2_$tag.$e" "$P/plots/zenith_fullprofile_l2.$e"
  [ -f "storm_l2_${tag}_cv.$e" ] && cp "storm_l2_${tag}_cv.$e" "$P/plots/zenith_fullprofile_l2_common_volume.$e"
  [ -f "window_check.$e" ] && cp "window_check.$e" "$P/plots/tristatic_common_volume_window.$e"
  [ -f "tristatic_acf_no_signal_examples.$e" ] && cp "tristatic_acf_no_signal_examples.$e" "$P/plots/"
  true
done
if [ -f README.txt ]; then cp README.txt "$P/README.txt"; fi
echo "common volume marker for the zenith map: STORM_MARK_ALT_KM=$cv storm_joint storm_l2_${tag}_cv ..."
(cd pkg && rm -f "../syisr_storm_$tag.zip" && zip -qr "../syisr_storm_$tag.zip" "syisr_storm_$tag")
unzip -tq "syisr_storm_$tag.zip"
