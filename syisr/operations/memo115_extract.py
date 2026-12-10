"""Collect one UTC day of LP480 and one of alternating-code (AC) 30-minute window fits.

Usage: memo115_extract.py LP_SNAPSHOT_DIR LP_DAY AC_FITS_DIR AC_DAY OUTPUT.h5 [--lp-velocity DIR]

LP_SNAPSHOT_DIR holds compact LP480 window fits named <window start UTC s>.h5
(range-corrected calibrated snapshot). AC_FITS_DIR holds AC shared-composition
beam fits named <window start>_az<raw>_el<raw>.h5. Days are YYYYMMDD (UTC).
--lp-velocity takes LP velocity, detection significance and fit status from
another snapshot of the same day (a refit on the same gates, before the range
relabel), keeping range, altitude and density of LP_SNAPSHOT_DIR.

Groups lp/ and ac/ hold [window, beam, gate] arrays padded with NaN:
  range_km, altitude_km, los_velocity_m_s (positive toward the radar), ne_m3,
plus [window, beam] exposure_s and ok (1 converged; for AC 2 when the optimizer
stopped at its iteration limit; 0 no usable fit), and
[beam] azimuth_deg, elevation_deg. LP gates are the stored 5 km profile
evaluation points; AC gates are the native-resolution gates with the plasma
state evaluated at each gate (gate.node). LP also stores short-lag detection
significance and residual RMS. Beams are ordered by (azimuth, elevation).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

RE = 6371.0


def load(path):
    with h5py.File(path) as f:
        return json.loads(f["json_utf8"][:].tobytes())


def slant_range(z, el):
    """Spherical-Earth slant range to altitude z (km) at elevation el (deg)."""
    s = np.sin(np.radians(el))
    return -RE * s + np.sqrt((RE * s) ** 2 + z * z + 2 * RE * z)


def day_start(day):
    return int(datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp())


def pack(rows, nw, beams, fields):
    nb = len(beams)
    ng = max(len(r["altitude_km"]) for r in rows.values())
    out = {k: np.full((nw, nb, ng), np.nan) for k in fields}
    exposure = np.full((nw, nb), np.nan)
    ok = np.zeros((nw, nb), np.uint8)
    for (w, key), r in rows.items():
        b = beams.index(key)
        for k in fields:
            v = np.asarray(r[k], float)
            out[k][w, b, : v.size] = v
        exposure[w, b] = r["exposure_s"]
        ok[w, b] = r["ok"]
    return out, exposure, ok


def lp_day(root, day):
    t0 = day_start(day)
    rows = {}
    for w in range(48):
        p = root / f"{t0 + 1800 * w}.h5"
        if not p.exists():
            continue
        x = load(p)
        accepted = x["status"] in ("converged", "data_stable_gradient_pending")
        for b in x["beams"]:
            key = (round(b["azimuth_deg"], 1), round(b["elevation_deg"], 1))
            z = np.asarray(b["altitude_km"], float)
            rms = b.get("residual_rms_sigma")
            rows[(w, key)] = {
                "altitude_km": z,
                "range_km": slant_range(z, b["elevation_deg"]),
                "los_velocity_m_s": b["velocity_m_s"],
                "ne_m3": b["ne_m3"],
                "short_lag_detection_sigma": b["short_lag_detection_sigma"],
                "exposure_s": b["exposure_s"],
                "ok": int(accepted and rms is not None and rms <= 3.0),
            }
    return rows


def lp_override(rows, root, day):
    """Velocity and fit status from a refit snapshot on the same gates."""
    refit = lp_day(root, day)
    assert refit.keys() == rows.keys(), "refit windows and beams differ"
    for k, r in rows.items():
        q = refit[k]
        assert len(q["altitude_km"]) == len(r["altitude_km"]), "refit gates differ"
        for f in ("los_velocity_m_s", "short_lag_detection_sigma", "ok"):
            r[f] = q[f]
    return rows


def ac_day(root, day):
    t0 = day_start(day)
    rows = {}
    for p in sorted(root.glob("*_az*_el*.h5")):
        start = int(p.name.split("_")[0])
        w, rem = divmod(start - t0, 1800)
        if rem or not 0 <= w < 48:
            continue
        x = load(p)
        key = (round(x["job"]["az"], 1), round(x["job"]["el"], 1))
        g = x["gates"]
        rows[(w, key)] = {
            "altitude_km": [q["altitude_km"] for q in g],
            "range_km": [q["range_km"] for q in g],
            "los_velocity_m_s": [q["node"]["velocity_m_s"] for q in g],
            "ne_m3": [q["ne_m3"] for q in g],
            "exposure_s": x["exposure_s"],
            # 1 converged; 2 stopped at the iteration limit (a fit, not yet converged).
            "ok": 1 if x["nominal_fit"]["status"] in ("converged", "data_stable_gradient_pending")
            else 2 if x["nominal_fit"]["status"] == "iteration_limit" else 0,
        }
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lp_root", type=Path)
    p.add_argument("lp_day")
    p.add_argument("ac_root", type=Path)
    p.add_argument("ac_day")
    p.add_argument("output", type=Path)
    p.add_argument("--lp-velocity", type=Path)
    a = p.parse_args()
    lp = lp_day(a.lp_root, a.lp_day)
    if a.lp_velocity:
        lp = lp_override(lp, a.lp_velocity, a.lp_day)
    tmp = a.output.with_suffix(".partial.h5")
    with h5py.File(tmp, "w") as f:
        for name, rows, day, src, fields in [
            ("lp", lp, a.lp_day, a.lp_root,
             ["altitude_km", "range_km", "los_velocity_m_s", "ne_m3", "short_lag_detection_sigma"]),
            ("ac", ac_day(a.ac_root, a.ac_day), a.ac_day, a.ac_root,
             ["altitude_km", "range_km", "los_velocity_m_s", "ne_m3"]),
        ]:
            beams = sorted({k for _, k in rows})
            arrays, exposure, ok = pack(rows, 48, beams, fields)
            g = f.create_group(name)
            g["window_start_utc_s"] = day_start(day) + 1800 * np.arange(48, dtype=np.int64)
            g["azimuth_deg"] = np.array([b[0] for b in beams])
            g["elevation_deg"] = np.array([b[1] for b in beams])
            for k, v in arrays.items():
                g.create_dataset(k, data=v, compression="gzip", shuffle=True)
            g["exposure_s"] = exposure
            g["ok"] = ok
            g.attrs["source"] = str(src)
            g.attrs["day"] = day
            if name == "lp" and a.lp_velocity:
                g.attrs["velocity_source"] = str(a.lp_velocity)
            print(name, day, len(beams), "beams", len(rows), "beam windows", int((ok == 1).sum()), "converged", int((ok == 2).sum()), "iteration limit")
        f["lp/los_velocity_m_s"].attrs["sign"] = "Positive toward the radar"
        f["ac/los_velocity_m_s"].attrs["sign"] = "Positive toward the radar"
        f.attrs["generator"] = "syisr/operations/memo115_extract.py"
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
