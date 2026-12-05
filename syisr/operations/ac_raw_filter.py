#!/usr/bin/env python3
"""Link the alternating-code raw files of one day into a separate directory.

Usage: ac_raw_filter.py RAW_DAY_DIR OUT_DIR

`syisr_ac index` stops on frames of other experiments, so mixed-mode days
are indexed from a directory holding only symbolic links to the files whose
first frame is the SYISR alternating code: waveform 3, big code 51, 100 kHz
sampling, 1334 samples and 640 us pulse. Header offsets follow src/reader.rs
and the criteria follow src/campaign.rs. Prints the number of linked and
skipped files and exits with status 1 when no file qualifies.
"""
import os
import struct
import sys

RATES = {0: 4e6, 1: 1e5, 2: 2e5, 3: 4e5, 4: 20e6, 5: 16e6}


def is_ac(path):
    with open(path, "rb") as f:
        b = f.read(1024)
    if len(b) < 1024 or struct.unpack_from("<I", b, 0)[0] != 0xAAAA5555:
        return False

    def u16(o):
        return struct.unpack_from("<H", b, o)[0]

    return (b[36] >> 4 == 3 and u16(936) == 51 and RATES.get(b[36] & 15) == 1e5
            and struct.unpack_from("<I", b, 768)[0] == 1334 and u16(988) == 640)


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    linked = skipped = 0
    for name in sorted(os.listdir(raw)):
        src = os.path.join(raw, name)
        if not os.path.isfile(src):
            continue
        try:
            ok = is_ac(src)
        except OSError:
            ok = False
        if not ok:
            skipped += 1
            continue
        dst = os.path.join(out, name)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)
        linked += 1
    print(f"AC_RAW_FILTER linked {linked} skipped {skipped}", flush=True)
    sys.exit(0 if linked else 1)


if __name__ == "__main__":
    main()
