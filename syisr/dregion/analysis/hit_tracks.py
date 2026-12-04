"""Group hard-target detections into tracks (satellites vs meteors).

    python hit_tracks.py hits-DAY.h5 tracks-DAY.h5

Detections above 30 km observed range with SNR > 30 are linked frame to frame
within one beam when consecutive detections are < 0.2 s apart and within
0.5 km of each other in observed (possibly aliased) range. A track's
linear-fit range rate is compared with the intra-pulse Doppler shift
(v = -f lambda / 2, positive Doppler = approaching) to separate coherent
hard targets from noise.
"""
import sys
import h5py
import numpy as np

C = 299_792_458.0
LAM = C / 430e6

src, dst = sys.argv[1], sys.argv[2]
f = h5py.File(src, "r")
d = {k: f[k][:] for k in ["time_unix_s", "elevation_deg", "azimuth_deg", "range_km", "snr", "doppler_hz", "lag_samples"]}
m = (d["range_km"] > 30) & (d["snr"] > 30)
d = {k: v[m] for k, v in d.items()}
vert = d["elevation_deg"] > 89
tracks = []
for beam in (True, False):
    idx = np.where(vert == beam)[0]
    idx = idx[np.argsort(d["time_unix_s"][idx])]
    open_ = []  # list of lists of indices
    for i in idx:
        t, r = d["time_unix_s"][i], d["range_km"][i]
        best = None
        for tr in open_:
            j = tr[-1]
            if 0 < t - d["time_unix_s"][j] < 0.2 and abs(r - d["range_km"][j]) < 0.5:
                if best is None or abs(r - d["range_km"][j]) < abs(r - d["range_km"][best[-1]]):
                    best = tr
        if best is None:
            open_.append([i])
        else:
            best.append(i)
        # retire stale tracks
        keep = []
        for tr in open_:
            if t - d["time_unix_s"][tr[-1]] > 0.5:
                tracks.append(tr)
            else:
                keep.append(tr)
        open_ = keep
    tracks += open_

rows = []
for tr in tracks:
    tr = np.array(tr)
    t = d["time_unix_s"][tr]
    r = d["range_km"][tr]
    s = d["snr"][tr]
    dop = d["doppler_hz"][tr]
    n = len(tr)
    if n >= 3:
        p = np.polyfit(t - t.mean(), r, 1)
        rr = p[0]
        resid = np.std(r - np.polyval(p, t - t.mean()))
    else:
        rr, resid = np.nan, np.nan
    k = np.argmax(s)
    rows.append(dict(
        t_start=t.min(), t_end=t.max(), t_peak=t[k], n=n, vertical=float(d["elevation_deg"][tr[0]] > 89),
        el=d["elevation_deg"][tr[0]], az=d["azimuth_deg"][tr[0]],
        r_peak=r[k], snr_peak=s[k], rate_kms=rr, resid_km=resid,
        dop_median=np.median(dop), vdop_kms=-np.median(dop) * LAM / 2 / 1e3,
    ))
keys = list(rows[0].keys())
with h5py.File(dst, "w") as o:
    for k in keys:
        o[k] = np.array([r[k] for r in rows], dtype=float)
    o.attrs["source"] = src
    o.attrs["radar_wavelength_m"] = LAM
print(f"{len(rows)} tracks; >=10 detections: {sum(r['n'] >= 10 for r in rows)}")
