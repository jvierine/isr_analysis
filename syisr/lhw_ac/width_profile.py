"""Equivalent spectral width versus altitude for the five fixed LHW beams.

    conda run -n base python width_profile.py OUT.h5 --prediction PRED.h5 \
        --session LABEL BEAM_DIR [--session LABEL BEAM_DIR ...]

For each spectrum S(f) (signed normalized PSD for measurements, beam-averaged
ne*See for the Memo 73 prediction), the equivalent width is

    W = sum_{|f|<=F} S(f) df / max_{|f|<=2 kHz} S(f),   F = 20 kHz.

Measured spectra are first smoothed by a running mean over SMOOTH_KM in
altitude, because single 2 km gates are noisy. The "narrowest altitude" is
the parabola-refined interior minimum of W within +-NARROW_SEARCH_KM of the
beam's IGRF perpendicular altitude, above 130 km; collisions also narrow the
spectrum towards the E region, so a beam whose width keeps decreasing
downward has no interior minimum and is reported as NaN. Widths depend on the lag window; measured and predicted
widths use 630 and 620 us triangular windows and are comparable only in shape.
"""
import argparse
import h5py
import numpy as np

F_MAX = 20e3
PEAK_HALF = 2e3
SMOOTH_KM = 10.
NARROW_SEARCH_KM = 60.
E_REGION_KM = 130.
TARGETS = [150, 200, 250, 300, 350]


def width(freq, s):
    """Equivalent width (Hz) of spectra s[..., f]."""
    band = np.abs(freq) <= F_MAX
    core = np.abs(freq) <= PEAK_HALF
    df = np.median(np.diff(freq))
    peak = s[..., core].max(axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        w = s[..., band].sum(axis=-1) * df / peak
    return np.where(peak > 0, w, np.nan)


def smooth(z, s, km):
    dz = np.median(np.diff(z))
    n = max(1, int(round(km / dz)))
    k = np.ones(n) / n
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, s)


def narrowest(z, w, z_perp):
    """Parabola-refined local minimum of w within the search window; NaN when
    the smallest value lies on the window edge (no interior minimum)."""
    sel = np.flatnonzero((np.abs(z - z_perp) <= NARROW_SEARCH_KM) & (z >= E_REGION_KM) & np.isfinite(w))
    if sel.size < 3:
        return np.nan, np.nan
    i = sel[np.argmin(w[sel])]
    if i in (sel[0], sel[-1]):
        return np.nan, np.nan
    zz, ww = z[i - 1:i + 2], w[i - 1:i + 2]
    c = np.polyfit(zz - z[i], ww, 2)
    if c[0] <= 0:
        return z[i], w[i]
    x = -c[1] / (2 * c[0])
    return z[i] + x, np.polyval(c, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--prediction', required=True)
    ap.add_argument('--session', nargs=2, action='append', metavar=('LABEL', 'BEAM_DIR'), required=True)
    a = ap.parse_args()
    with h5py.File(a.out, 'w') as out:
        out.attrs['definition'] = ('W = sum_{|f|<=20 kHz} S df / max_{|f|<=2 kHz} S; measured spectra '
                                   f'smoothed over {SMOOTH_KM} km; narrowest altitude within '
                                   f'+-{NARROW_SEARCH_KM} km of the IGRF perpendicular altitude, above {E_REGION_KM} km; '
                                   'parabola-refined interior minimum, NaN if none')
        out['target_altitude_km'] = TARGETS
        with h5py.File(a.prediction) as h:
            z = h['altitude_km'][:]
            w = width(h['frequency_hz'][:], h['beam_averaged_ne_See_m3_per_hz'][:])
        g = out.create_group('prediction')
        g['altitude_km'] = z
        g['equivalent_width_hz'] = w
        g['narrowest_altitude_km'] = [narrowest(z, w[j], TARGETS[j])[0] for j in range(5)]
        g.attrs['source'] = a.prediction
        for k, (label, d) in enumerate(a.session):
            g = out.create_group(f'session{k}')
            g.attrs['label'] = label
            ws, perp, nar, t0, t1, zs = [], [], [], None, None, None
            for t in TARGETS:
                with h5py.File(f'{d}/beam-{t}km.h5') as h:
                    z = h['altitude_km'][:]
                    s = smooth(z, h['normalized_psd_1e4_per_hz'][0], SMOOTH_KM)
                    w = width(h['frequency_hz'][:], s)
                    zp = float(h.attrs['predicted_perpendicular_altitude_km'])
                    t0, t1 = h['window_start_utc_s'][0], h['window_end_utc_s'][0]
                ws.append(w); perp.append(zp); nar.append(narrowest(z, w, zp)[0]); zs = z
            g['altitude_km'] = zs
            g['equivalent_width_hz'] = np.array(ws)
            g['perpendicular_altitude_km'] = perp
            g['narrowest_altitude_km'] = nar
            g['window_utc_s'] = [t0, t1]
            print(label, 'perp', np.round(perp, 1), 'narrowest', np.round(nar, 1),
                  'offset', np.round(np.array(nar) - perp, 1))


if __name__ == '__main__':
    main()
