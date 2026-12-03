#!/bin/bash
# Usage: sbatch tristatic_fit_day.sh DAY STEER AC_ROOT TRI_ROOT [TRISTATIC_BIN]
# Sanya-Danzhou-Wenchang joint fit of one day (tristatic fit). AC_ROOT holds
# the Sanya per-visit decode (DAY-v3allvisit) and its full-profile fits
# (DAY-v3allvisit-joint), from which Ne and H+ are taken; TRI_ROOT holds the
# remote decodes DZ-DAY and WC-DAY (tristatic_decode.sh). Remote receiver
# delays equal Sanya's, 171 us (memo 93). STEER is the phase-table steering
# scale (1.0). Writes TRI_ROOT/fit_DAY_sSTEER.h5.
#SBATCH --partition=node
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
day=${1:?YYYYMMDD}; steer=${2:?steering scale}; ac=${3:?AC root}; tri=${4:?tri-static root}
bin=${5:-$tri/bin/tristatic}
cd "$tri"
mkdir -p logs
TRISTATIC_VERBOSE=1 "$bin" fit "fit_${day}_s${steer}.h5" "$steer" 171,171 \
  "$ac/${day}-v3allvisit" "$ac/${day}-v3allvisit-joint" "DZ-$day" "WC-$day" 2>"logs/fit_${day}_s${steer}.err"
