"""Collect one year of LP480 per-beam F-region LOS velocities for vector inversion.

Usage: lp480_year_beams.py CALIBRATED_ROOT YEAR OUTPUT.h5

Reads CALIBRATED_ROOT/YYYYMM/snapshot/*.h5 (range-corrected compact window fits)
and samples every fitted beam on a common 10 km altitude grid, 200-600 km, by
linear interpolation between stored gates (no extrapolation). Stored LOS
velocity follows the fit convention: positive toward the radar. Support flags
are kept per sample so the vector inversion can select usable beams.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

HEIGHT = np.arange(200., 601., 10.)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("year", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    t0 = int(datetime(a.year, 1, 1, tzinfo=timezone.utc).timestamp())
    nt = (int(datetime(a.year + 1, 1, 1, tzinfo=timezone.utc).timestamp()) - t0) // 1800
    beams = {}
    rows = []
    for month in range(1, 13):
        n = 0
        for path in sorted((a.root / f"{a.year}{month:02d}" / "snapshot").glob("*.h5")):
            if "checkpoint" in path.name or "partial" in path.name:
                continue
            with h5py.File(path) as f:
                w = json.loads(f["json_utf8"][:].tobytes())
            off = w["start_utc_s"] - t0
            if off % 1800 or not 0 <= off // 1800 < nt:
                continue
            status = {"converged": 1, "data_stable_gradient_pending": 2}.get(w["status"], 3)
            for b in w["beams"]:
                key = (round(b["azimuth_deg"], 2), round(b["elevation_deg"], 2))
                k = beams.setdefault(key, len(beams))
                z = np.asarray(b["altitude_km"], float)
                inside = (HEIGHT >= z[0]) & (HEIGHT <= z[-1])
                interp = lambda v: np.where(inside, np.interp(HEIGHT, z, np.asarray(v, float)), np.nan)
                det = np.asarray(b["short_lag_detection_sigma"], float)
                tsup = np.asarray(b["temperature_data_supported"], float)
                rows.append((off // 1800, k, status, b.get("residual_rms_sigma") or np.nan,
                             interp(b["velocity_m_s"]), interp(b["ne_m3"]),
                             interp(det), interp(tsup)))
            n += 1
        print(f"{a.year}-{month:02d}", n, flush=True)
    nb = len(beams)
    shape = (nt, nb, HEIGHT.size)
    v, ne, det, tsup = (np.full(shape, np.nan, np.float32) for _ in range(4))
    status = np.zeros((nt, nb), np.uint8)
    rms = np.full((nt, nb), np.nan, np.float32)
    for i, k, s, r, vv, nn, dd, tt in rows:
        v[i, k], ne[i, k], det[i, k], tsup[i, k] = vv, nn, dd, tt
        status[i, k], rms[i, k] = s, r
    order = sorted(beams, key=beams.get)
    tmp = a.output.with_suffix(".partial.h5")
    with h5py.File(tmp, "w") as f:
        f["window_start_utc_s"] = t0 + 1800 * np.arange(nt, dtype=np.int64)
        f["altitude_km"] = HEIGHT
        f["beam_azimuth_deg"] = np.array([b[0] for b in order])
        f["beam_elevation_deg"] = np.array([b[1] for b in order])
        for name, x in [("los_velocity_m_s", v), ("ne_m3", ne),
                        ("short_lag_detection_sigma", det), ("temperature_support_fraction", tsup)]:
            f.create_dataset(name, data=x, compression="gzip", shuffle=True)
        f["status_code"] = status
        f["residual_rms_sigma"] = rms
        f["los_velocity_m_s"].attrs["sign"] = "Positive toward the radar"
        f.attrs["altitude"] = "Satellite-delay-corrected (-162 us) topside relabel"
        f.attrs["generator"] = "syisr/operations/lp480_year_beams.py"
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
