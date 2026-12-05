"""Collect SYISR, SAMI2 and IRI2020 H+ fractions for the May 2024 storm on one grid.

Usage:
  conda run -n base python storm_model_cube.py SNAPSHOT_DIR SAMI2_HDF IRI_DRIVER IRI_DATA_DIR OUTPUT_HDF

SNAPSHOT_DIR  completed LP480 30-minute window fits (compact JSON snapshots)
SAMI2_HDF     SAMI2 run sampled at Sanya on radar window midpoints
IRI_DRIVER    compiled operations/iri_profile_driver.f90
IRI_DATA_DIR  directory holding the IRI2020 coefficient and index files

Grid: zenith look, 30-minute windows 10-17 May 2024 (midpoints), 500-1800 km
every 5 km. Missing radar windows stay NaN.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

LAT, LON = 18.3492, 109.6222
Z = np.arange(500.0, 1800.0 + 1e-9, 5.0)
START = int(datetime(2024, 5, 10, tzinfo=timezone.utc).timestamp())
STOP = int(datetime(2024, 5, 17, tzinfo=timezone.utc).timestamp())


def h_supported(fit, z):
    """Shared-H support test used by lp480_maps: two beams with >=5 sigma detection."""
    if fit["status"] not in ("converged", "data_stable_gradient_pending"):
        return False
    n = 0
    for b in fit["beams"]:
        alt = np.asarray(b["altitude_km"])
        i = np.searchsorted(alt, z)
        if i < len(alt) and alt[i] == z and b["residual_rms_sigma"] <= 3:
            s = b["short_lag_detection_sigma"][i]
            n += s is not None and np.isfinite(s) and s >= 5
    return n >= 2


def main(snapshots, sami2_path, driver, iri_dir, output):
    starts = np.arange(START, STOP, 1800)
    mid = starts + 900
    nt, nz = len(starts), len(Z)

    radar = dict(h=np.full((nt, nz), np.nan), ne=np.full((nt, nz), np.nan), ti=np.full((nt, nz), np.nan),
                 weak=np.ones((nt, nz), bool), ti_weak=np.ones((nt, nz), bool))
    for path in sorted(Path(snapshots).glob("*.h5")):
        t0 = int(path.stem)
        if not START <= t0 < STOP:
            continue
        with h5py.File(path) as f:
            fit = json.loads(f["json_utf8"][:].tobytes())
        beam = next((b for b in fit["beams"] if b["elevation_deg"] > 89), None)
        if beam is None:
            continue
        k = (t0 - START) // 1800
        alt = np.asarray(beam["altitude_km"])
        for j, z in enumerate(Z):
            i = np.searchsorted(alt, z)
            if i < len(alt) and alt[i] == z:
                radar["h"][k, j] = beam["h_fraction"][i]
                radar["ne"][k, j] = beam["ne_m3"][i]
                radar["weak"][k, j] = not h_supported(fit, z)
                radar["ti"][k, j] = beam["ti_k"][i]
                radar["ti_weak"][k, j] = (fit["status"] not in ("converged", "data_stable_gradient_pending")
                                          or not beam["residual_rms_sigma"] <= 3
                                          or not beam["temperature_data_supported"][i])

    with h5py.File(sami2_path) as f:
        st = f["utc_midpoint_unix_s"][:]
        sz = f["altitude_km"][:]
        sh = f["sami2/h_fraction"][:]
        sne = f["sami2/ne_m3"][:]
        sti = f["sami2/major_ion_temperature_k"][:]
        sami2_attrs = {k: str(v) for k, v in f.attrs.items()}
    ti = np.array([np.argmin(abs(st - m)) for m in mid])
    assert np.all(abs(st[ti] - mid) < 1), "SAMI2 samples are not on radar window midpoints"
    zi = np.searchsorted(sz, Z)
    assert np.all(sz[zi] == Z)
    sami2_h, sami2_ne, sami2_ti = sh[ti][:, zi], sne[ti][:, zi], sti[ti][:, zi]

    lines = []
    for m in mid:
        d = datetime.fromtimestamp(int(m), timezone.utc)
        ut = d.hour + d.minute / 60 + d.second / 3600
        lines.append(f"{d.year} {d.month} {d.day} {ut:.6f} {LAT} {LON} {Z[0]} {Z[-1]} 5")
    run = subprocess.run([str(Path(driver).resolve())], cwd=iri_dir, input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True)
    rows = np.loadtxt(run.stdout.splitlines())
    assert rows.shape[0] == nt * nz, rows.shape
    rows = rows.reshape(nt, nz, -1)
    assert np.allclose(rows[0, :, 0], Z)
    iri_ne, iri_h, iri_he, iri_ti = rows[..., 1], rows[..., 2], rows[..., 3], rows[..., 6]

    with h5py.File(output, "w") as f:
        f.attrs["description"] = (
            "H+ fraction (of total ions) over Sanya zenith, 10-17 May 2024, 30-minute window midpoints. "
            "SYISR: LP480 shared-H full-profile fits, He+=0, H prescribed 0 below 500 km; weak_support marks "
            "heights with fewer than two beams at >=5 sigma short-lag detection (not uncertainty). "
            "SAMI2: NRL SAMI2-1.00 with historical F10.7/Ap, HWM14 and climatological Fejer-Scherliess drifts. "
            "IRI2020: TBT2015 topside composition, JF22 fractions of total ions, storm foF2 option default.")
        f.attrs["generator"] = "operations/storm_model_cube.py; IRI via operations/iri_profile_driver.f90"
        f.attrs["latitude_deg"], f.attrs["longitude_deg"] = LAT, LON
        for k, v in sami2_attrs.items():
            f.attrs["sami2_" + k] = v
        f["utc_midpoint_unix_s"] = mid
        f["altitude_km"] = Z
        f["syisr/h_fraction"] = radar["h"]
        f["syisr/ne_m3"] = radar["ne"]
        f["syisr/weak_support"] = radar["weak"].astype(np.uint8)
        f["syisr/ti_k"] = radar["ti"]
        f["syisr/ti_weak_support"] = radar["ti_weak"].astype(np.uint8)
        f["sami2/h_fraction"] = sami2_h
        f["sami2/ne_m3"] = sami2_ne
        f["sami2/ti_k"] = sami2_ti  # density-weighted H+/O+/He+ mean
        f["iri/h_fraction"] = iri_h
        f["iri/he_fraction"] = iri_he
        f["iri/ne_m3"] = iri_ne
        f["iri/ti_k"] = iri_ti
    print(f"{nt} windows, {int(np.isfinite(radar['h'][:, 0]).sum())} with radar fits -> {output}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
