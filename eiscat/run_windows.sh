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
if [[ ! $cadence =~ ^[1-9][0-9]*$ ]] || ((86400 % cadence)); then
    echo "Window duration must divide a UTC day" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cargo build --release --manifest-path "$here/Cargo.toml"
mkdir -p "$out"
windows=$(mktemp -d)
trap 'rm -rf "$windows"' EXIT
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

for list in "$windows"/*; do
    [[ -f $list ]] || continue
    slot=${list##*/}
    s=$((slot*cadence%86400))
    tag=$(printf '%06d' "$(hhmmss "$s")")
    target="$out/$tag.h5"
    [[ ! -e $target ]] || continue
    records=()
    while IFS= read -r -d '' file; do records+=("$file"); done <"$list"
    if RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2} "$here/target/release/eiscat-analysis" \
        fit-gates "$layout" "$target.partial" "$block" "$(hhmmss "$s")" \
        "$(hhmmss "$((s+cadence))")" "${records[@]}" >"$out/$tag.log" 2>&1; then
        mv "$target.partial" "$target"
    else
        echo "Window $tag failed; see $out/$tag.log" >&2
    fi
done
