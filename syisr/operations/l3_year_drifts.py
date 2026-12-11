"""Extract SYISR L3 V, Uexb, U (full-profile files) for one year: 250-400 km medians
on the native time grid, plus 100-1000 km maps for a date range. Writes HDF5.

Usage: l3_year_drifts.py L3_ROOT YEAR OUTPUT.h5 MAP_FIRST_YYYYMMDD MAP_LAST_YYYYMMDD

L3_ROOT/YYYYMMDD/{V,Uexb,U}/ hold the daily MATLAB files; times are UTC.
Output feeds plots/src/bin/drift_l3_compare.rs."""
import sys, os, glob
from datetime import datetime, timezone
import numpy as np, scipy.io as sio, h5py
root, year, out, m0, m1 = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
specs = {"V": ("V", "{d}_V.mat"), "Uexb": ("Uexb", "{d}_Uexb.mat"), "U": ("U", "{d}_Neutral_wind.mat")}
comps = ["e", "n", "v", "pe", "pn", "ap"]
zmap = np.arange(100., 1001., 10.)
ser = {p: {c: [] for c in comps + ["t"]} for p in specs}
maps = {p: {c: [] for c in ["e", "n", "v", "pe", "pn", "ap", "t"]} for p in specs}
for dd in sorted(glob.glob(f"{root}/{year}????")):
    d = os.path.basename(dd)
    for p, (sub, pat) in specs.items():
        f = f"{dd}/{sub}/{pat.format(d=d)}"
        if not os.path.exists(f): continue
        try: m = sio.loadmat(f, squeeze_me=True)
        except Exception as e: print("skip", f, e); continue
        t = np.array([datetime.strptime(str(s), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp() for s in np.atleast_1d(m["Time"])])
        z = np.asarray(m["altitude_out"], float)
        keep = (t >= datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=timezone.utc).timestamp()) & (t < datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=timezone.utc).timestamp() + 86400)
        s = (z >= 250) & (z <= 400)
        ser[p]["t"].append(t[keep])
        inmap = m0 <= d <= m1
        if inmap: maps[p]["t"].append(t[keep])
        for c in comps:
            x = np.asarray(m[f"{p}_{c}"], float)[keep]
            ser[p][c].append(np.nanmedian(x[:, s], axis=1))
            if inmap:
                maps[p][c].append(np.array([np.interp(zmap, z, r, left=np.nan, right=np.nan) for r in x]))
    print(d, flush=True)
with h5py.File(out, "w") as h:
    h.attrs["source"] = "SYISR L3 full-profile V, Uexb, U files; 250-400 km medians; times read as UTC"
    h["map_altitude_km"] = zmap
    for p in specs:
        g = h.create_group(p)
        g["time_utc_s"] = np.concatenate(ser[p]["t"])
        for c in comps: g[f"median_250_400_{c}_m_s"] = np.concatenate(ser[p][c])
        if maps[p]["t"]:
            g["map_time_utc_s"] = np.concatenate(maps[p]["t"])
            for c in comps: g.create_dataset(f"map_{c}_m_s", data=np.concatenate(maps[p][c]).astype(np.float32), compression="gzip")
print("wrote", out)
