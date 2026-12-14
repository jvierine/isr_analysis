#!/usr/bin/env bash
# Schedule independent Rust fits for one UTC day and experiment.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 LAYOUT EXTRACTED_RECORDS OUTPUT_DIR BLOCK" >&2
    exit 2
fi
layout=$1
root=$2
out=$3
block=$4
cadence=${EISCAT_WINDOW_SECONDS:-180}
seed_cadence=${EISCAT_INITIAL_WINDOW_SECONDS:-540}
jobs=${EISCAT_JOBS:-1}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "EISCAT_JOBS must be a positive integer" >&2
    exit 2
fi
if [[ ! $cadence =~ ^[1-9][0-9]*$ ]] || ((86400 % cadence)); then
    echo "Window duration must divide a UTC day" >&2
    exit 2
fi
if [[ -n ${EISCAT_INITIAL_PROFILE_DIR:-} ]] &&
    { [[ ! $seed_cadence =~ ^[1-9][0-9]*$ ]] ||
      ((86400 % seed_cadence || seed_cadence < cadence)); }; then
    echo "Initial profile window must divide a UTC day and be at least as long as the fit window" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cargo build --release --manifest-path "$here/Cargo.toml"
mkdir -p "$out"
windows=$(mktemp -d)
scratch=$(mktemp -d "$out/.fit.XXXXXX")
trap 'rm -rf "$windows" "$scratch"' EXIT
# EISCAT MAT basenames encode seconds since January 1. Use them only
# to route files to candidate jobs. The Rust fitter checks record UTC.
while IFS= read -r -d '' file; do
    base=${file##*/}
    stamp=${base%.mat.bz2}
    [[ $stamp =~ ^[0-9]{8}$ ]] || continue
    slot=$((10#$stamp / cadence))
    printf '%s\0' "$file" >>"$windows/$slot"
done < <(find "$root" -type f -name '*.mat.bz2' -print0)

hhmmss() {
    local s=$1
    printf '%d' "$((s/3600*10000 + s/60%60*100 + s%60))"
}

fit_window() (
    list=$1
    slot=${list##*/}
    s=$((slot*cadence%86400))
    tag=$(printf '%06d' "$(hhmmss "$s")")
    target="$out/$tag.h5"
    [[ ! -e $target ]] || exit 0
    records=()
    while IFS= read -r -d '' file; do records+=("$file"); done <"$list"
    unset EISCAT_INITIAL_PROFILE EISCAT_INITIAL_PROFILE_RIGHT
    if [[ -n ${EISCAT_INITIAL_PROFILE_DIR:-} ]]; then
        left=$(( (s + cadence / 2) / seed_cadence * seed_cadence ))
        if ((s + cadence / 2 < left + seed_cadence / 2)); then
            left=$((left - seed_cadence))
        fi
        for start in "$left" "$((left + seed_cadence))"; do
            ((start >= 0 && start < 86400)) || continue
            seed_tag=$(printf '%06d' "$(hhmmss "$start")")
            seed_path="$EISCAT_INITIAL_PROFILE_DIR/$seed_tag.h5"
            [[ -f $seed_path ]] || continue
            if [[ -z ${EISCAT_INITIAL_PROFILE:-} ]]; then
                export EISCAT_INITIAL_PROFILE="$seed_path"
            else
                export EISCAT_INITIAL_PROFILE_RIGHT="$seed_path"
            fi
        done
    fi
    if RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2} "$here/target/release/eiscat-analysis" \
        fit-gates "$layout" "$scratch/$tag.h5" "$block" "$(hhmmss "$s")" \
        "$(hhmmss "$((s+cadence))")" "${records[@]}" >"$out/$tag.log" 2>&1; then
        mv "$scratch/$tag.h5" "$target"
    else
        echo "Window $tag failed; see $out/$tag.log" >&2
    fi
)

lists=("$windows"/*)
worker() {
    for ((i=$1; i<${#lists[@]}; i+=jobs)); do
        [[ -f ${lists[i]} ]] || continue
        fit_window "${lists[i]}"
    done
}
workers=()
for ((j=0; j<jobs; j++)); do
    worker "$j" &
    workers+=("$!")
done
for pid in "${workers[@]}"; do
    wait "$pid"
done
