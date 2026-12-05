"""Collect one calendar year of LP480 zenith full-profile fits into an HDF5 cube.

Usage: lp480_year_zenith.py CALIBRATED_ROOT YEAR OUTPUT.h5

Reads the range-corrected compact window snapshots
CALIBRATED_ROOT/YYYYMM/snapshot/*.h5, selects the zenith look (elevation > 89
degrees) and resamples each fitted profile onto a fixed 5 km altitude grid by
nearest stored gate, without extrapolation. Support flags follow the monthly
zenith maps: accepted optimizer status and residual RMS <= 3 sigma, with
short-lag detection >= 5 sigma (density, H fraction) or stored temperature
data support (Ti, Te, velocity). H fraction below 500 km is prescribed zero
by the inversion and is flagged as supported but not measured.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

FIELDS = ("ne_m3", "ti_k", "te_k", "velocity_m_s", "h_fraction")
HEIGHT = np.arange(100., 1801., 5.)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("year", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    t0 = int(datetime(a.year, 1, 1, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(a.year + 1, 1, 1, tzinfo=timezone.utc).timestamp())
    nt = (t1 - t0) // 1800
    values = np.full((len(FIELDS), nt, HEIGHT.size), np.nan, np.float32)
    support = np.zeros(values.shape, np.uint8)
    status = np.zeros(nt, np.uint8)  # 0 none, 1 converged, 2 data-stable, 3 other
    rms = np.full(nt, np.nan, np.float32)
    beams_present = np.zeros(nt, np.uint8)
    for month in range(1, 13):
        files = sorted((a.root / f"{a.year}{month:02d}" / "snapshot").glob("*.h5"))
        n_month = 0
        for path in files:
            if "checkpoint" in path.name or "partial" in path.name:
                continue
            with h5py.File(path) as f:
                w = json.loads(f["json_utf8"][:].tobytes())
            offset = w["start_utc_s"] - t0
            if offset % 1800 or not 0 <= offset // 1800 < nt:
                continue
            i = offset // 1800
            beams_present[i] = len(w["beams"])
            b = next((beam for beam in w["beams"] if beam["elevation_deg"] > 89), None)
            if b is None:
                continue
            z = np.asarray(b["altitude_km"], float)
            assert np.all(np.diff(z) > 0), path
            j = np.searchsorted(z, HEIGHT).clip(1, len(z) - 1)
            j -= (HEIGHT - z[j - 1]) < (z[j] - HEIGHT)
            valid = (HEIGHT >= z[0] - 2.5) & (HEIGHT <= z[-1] + 2.5)
            for k, key in enumerate(FIELDS):
                values[k, i, valid] = np.asarray(b[key], float)[j[valid]]
            s = w["status"]
            status[i] = {"converged": 1, "data_stable_gradient_pending": 2}.get(s, 3)
            r = b.get("residual_rms_sigma")
            rms[i] = np.nan if r is None else r
            good = status[i] in (1, 2) and r is not None and r <= 3
            detected = np.asarray(b["short_lag_detection_sigma"], float)[j] >= 5
            temp = np.asarray(b["temperature_data_supported"], bool)[j]
            for k, flag in enumerate((detected, temp, temp, temp, detected)):
                support[k, i] = (good & flag & valid)
            support[4, i, HEIGHT < 500] = valid[HEIGHT < 500]
            n_month += 1
        print(f"{a.year}-{month:02d}", n_month, flush=True)
    tmp = a.output.with_suffix(".partial.h5")
    with h5py.File(tmp, "w") as f:
        f["window_start_utc_s"] = t0 + 1800 * np.arange(nt, dtype=np.int64)
        f["altitude_km"] = HEIGHT
        for k, key in enumerate(FIELDS):
            f.create_dataset(key, data=values[k], compression="gzip", shuffle=True)
            f.create_dataset(key + "_supported", data=support[k], compression="gzip")
        f["status_code"] = status
        f["status_code"].attrs["meaning"] = "0 no zenith fit, 1 converged, 2 data_stable_gradient_pending, 3 other"
        f["residual_rms_sigma"] = rms
        f["beams_in_window"] = beams_present
        f.attrs["beam"] = "SYISR zenith, elevation > 89 deg"
        f.attrs["altitude"] = "Satellite-delay-corrected (-162 us) topside relabel"
        f.attrs["resampling"] = "Nearest stored gate on 5 km grid, no extrapolation"
        f.attrs["generator"] = "syisr/operations/lp480_year_zenith.py"
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
