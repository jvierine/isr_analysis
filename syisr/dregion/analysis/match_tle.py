"""Match SYISR hard-target passes with catalogue orbits and fit the range scale.

    python match_tle.py tracks-DAY.h5 CATALOGUE.tle passes-DAY.h5

Tracks (hit_tracks.py) are merged into passes: same beam, peak times within
15 s and observed ranges within 3 km. For every pass the catalogue (two- or
three-line elements) is propagated with SGP4 to the pass peak time; objects
within --max-offset degrees of the beam axis are candidates. The observed
range is aliased by the pulse interval, so each candidate predicted slant
range R is reduced to the alias order n = round((R - r_obs) / U), with
U = c IPP / 2. The candidate with the smallest angular offset among those
whose alias residual is below 5 km is taken as the identification.

The range model fitted over identified passes is

    R(t) - r_obs = n U_eff + delta - Rdot(t) dt,

with delta the constant range offset (hardware delay, filter and code
alignment), U_eff the effective alias step (the true pulse interval) and dt
a frame time-stamp error. Passes with a predicted beam offset below 2 deg
enter the fit; 3-sigma outliers are removed iteratively. The echo of the
pulse transmitted n IPP earlier reflects within about 1 ms of the frame
time, which changes R by less than 10 m and is neglected.
"""
import sys
from datetime import datetime, timezone
import h5py
import numpy as np
from sgp4.api import Satrec, SatrecArray, jday
from skyfield.api import load, wgs84
from skyfield.sgp4lib import TEME
from skyfield.framelib import itrs

C_KM = 299_792.458
IPP_S = 1625e-6
U_NOM = C_KM * IPP_S / 2
SITE = dict(lat=18.3492, lon=109.6222, h_m=50.0)  # OSAYA, L2 file header
MAX_OFFSET_DEG = 3.0

tracks_path, tle_path, out_path = sys.argv[1:4]

# ---- passes from tracks -------------------------------------------------
f = h5py.File(tracks_path, "r")
T = {k: f[k][:] for k in f}
keep = (T["n"] >= 10) & np.isfinite(T["rate_kms"])
T = {k: v[keep] for k, v in T.items()}
passes = []
for vert in (1.0, 0.0):
    idx = np.where(T["vertical"] == vert)[0]
    idx = idx[np.argsort(T["t_peak"][idx])]
    groups = []
    for i in idx:
        if groups and T["t_peak"][i] - T["t_peak"][groups[-1][-1]] < 15 and abs(T["r_peak"][i] - T["r_peak"][groups[-1][-1]]) < 3:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups:
        k = g[np.argmax(T["snr_peak"][g])]
        passes.append(dict(t=T["t_peak"][k], r_obs=T["r_peak"][k], snr=T["snr_peak"][k], rate=T["rate_kms"][k],
                           az=T["az"][k], el=T["el"][k], vertical=vert, ntrack=len(g),
                           ndet=int(T["n"][g].sum())))
passes.sort(key=lambda p: p["t"])
print(f"{len(passes)} passes")

# ---- catalogue ----------------------------------------------------------
lines = [l.rstrip() for l in open(tle_path) if l.strip()]
sats, names = [], []
i = 0
while i < len(lines) - 1:
    if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
        nm = lines[i - 1][2:].strip() if i > 0 and lines[i - 1].startswith("0 ") else lines[i - 1].strip() if i > 0 and not lines[i - 1].startswith("2 ") else lines[i][2:7]
        sats.append(Satrec.twoline2rv(lines[i], lines[i + 1]))
        names.append(nm)
        i += 2
    else:
        i += 1
print(f"{len(sats)} catalogue objects")
arr = SatrecArray(sats)
norad = np.array([s.satnum for s in sats])
epoch_jd = np.array([s.jdsatepoch + s.jdsatepochF for s in sats])

ts = load.timescale()
site = wgs84.latlon(SITE["lat"], SITE["lon"], elevation_m=SITE["h_m"])
lat, lon = np.radians(SITE["lat"]), np.radians(SITE["lon"])
enu = np.array([
    [-np.sin(lon), np.cos(lon), 0],
    [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
    [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
])


def topo(t_unix):
    """Slant range (km), range rate (km/s), az, el (deg) of all objects."""
    dt = datetime.fromtimestamp(t_unix, timezone.utc)
    t = ts.from_datetime(dt)
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    e, r, v = arr.sgp4(np.array([jd]), np.array([fr]))
    r, v = r[:, 0, :], v[:, 0, :]
    R = TEME.rotation_at(t)  # GCRS -> TEME
    M = itrs.rotation_at(t) @ R.T  # TEME -> ITRS
    r_itrs = r @ M.T
    s_itrs = site.itrs_xyz.km
    d = r_itrs - s_itrs
    rng = np.linalg.norm(d, axis=1)
    loc = d @ enu.T
    el = np.degrees(np.arcsin(loc[:, 2] / rng))
    az = np.degrees(np.arctan2(loc[:, 0], loc[:, 1])) % 360
    return rng, az, el, e[:, 0]


def beam_offset(az, el, baz, bel):
    a, b = np.radians(az), np.radians(el)
    u = np.stack([np.cos(b) * np.sin(a), np.cos(b) * np.cos(a), np.sin(b)], -1)
    a0, b0 = np.radians(baz), np.radians(bel)
    u0 = np.array([np.cos(b0) * np.sin(a0), np.cos(b0) * np.cos(a0), np.sin(b0)])
    return np.degrees(np.arccos(np.clip(u @ u0, -1, 1)))


rows = []
for p in passes:
    rng, az, el, err = topo(p["t"])
    rng2, *_ = topo(p["t"] + 0.5)
    rng0, *_ = topo(p["t"] - 0.5)
    rate = rng2 - rng0
    baz, bel = (0.0, 90.0) if p["vertical"] else (p["az"], p["el"])
    off = beam_offset(az, el, baz, bel)
    ok = (err == 0) & (off < MAX_OFFSET_DEG)
    best = None
    for j in np.where(ok)[0]:
        n = int(round((rng[j] - p["r_obs"]) / U_NOM))
        res = rng[j] - n * U_NOM - p["r_obs"]
        if abs(res) < 5 and (best is None or off[j] < off[best[0]]):
            best = (j, n, res)
    row = dict(p)
    if best:
        j, n, res = best
        row.update(norad=float(norad[j]), name=names[j], R=rng[j], n_alias=float(n), resid_nom=res,
                   offset_deg=off[j], rate_pred=rate[j], age_days=p["t"] / 86400 + 2440587.5 - epoch_jd[j],
                   ncand=float(ok.sum()))
    rows.append(row)

ided = [r for r in rows if "R" in r]
print(f"identified {len(ided)} of {len(rows)} passes")
fit = {}
use = np.array([r["offset_deg"] < 2.0 for r in ided])
if use.sum() >= 4:
    y = np.array([r["R"] - r["r_obs"] for r in ided])
    A = np.array([[r["n_alias"], 1.0, -r["rate_pred"]] for r in ided])
    for _ in range(10):
        sol, *_ = np.linalg.lstsq(A[use], y[use], rcond=None)
        res = y - A @ sol
        sig = np.std(res[use], ddof=3)
        new = use & (np.abs(res) < 3 * sig)
        if (new == use).all():
            break
        use = new
    cov = sig**2 * np.linalg.inv(A[use].T @ A[use])
    err = np.sqrt(np.diag(cov))
    U_eff, delta, dt = sol
    fit = dict(alias_step_km=U_eff, alias_step_err_km=err[0], range_offset_km=delta, range_offset_err_km=err[1],
               time_offset_s=dt, time_offset_err_s=err[2], rms_km=sig, n_used=float(use.sum()),
               ipp_us=2 * U_eff / C_KM * 1e6, ipp_err_us=2 * err[0] / C_KM * 1e6)
    for r, u, e in zip(ided, use, res):
        r["fit_used"], r["fit_resid_km"] = float(u), e
    print(f"used {use.sum()}: U = {U_eff:.4f} +- {err[0]:.4f} km (IPP {fit['ipp_us']:.3f} +- {fit['ipp_err_us']:.3f} us), "
          f"delta = {delta * 1e3:.0f} +- {err[1] * 1e3:.0f} m, dt = {dt * 1e3:.1f} +- {err[2] * 1e3:.1f} ms, rms {sig * 1e3:.0f} m")
with h5py.File(out_path, "w") as o:
    allk = sorted({k for r in rows for k in r if k != "name"})
    for k in allk:
        o[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    o["name"] = np.array([r.get("name", "") for r in rows], dtype=h5py.string_dtype())
    o.attrs["alias_step_nominal_km"] = U_NOM
    for k, v in fit.items():
        o.attrs["fit_" + k] = v
    o.attrs["site_lat_deg"], o.attrs["site_lon_deg"], o.attrs["site_h_m"] = SITE["lat"], SITE["lon"], SITE["h_m"]
for r in rows:
    s = f"{r['t']:.1f} {'V' if r['vertical'] else 'O'} r_obs={r['r_obs']:8.3f} snr={r['snr']:10.0f} rate={r['rate']:6.3f}"
    if "R" in r:
        s += f"  {int(r['norad']):6d} {r['name'][:20]:20s} R={r['R']:8.2f} n={int(r['n_alias'])} res={r['resid_nom']:6.3f} off={r['offset_deg']:.2f} pred_rate={r['rate_pred']:6.3f} age={r['age_days']:.1f}d"
    print(s)
