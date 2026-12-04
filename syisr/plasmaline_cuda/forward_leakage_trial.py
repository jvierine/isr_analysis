"""Fit a forward ambiguity leakage template on the first plasma-line peak."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.signal import fftconvolve

root = Path(sys.argv[1])
with h5py.File(root/'masked-highpass-pilot/ordinary/profile-01-native.h5') as f:
    original = f['signed_linear_excess'][:]
    freq = f['frequency_hz'][:]
    r = f['slant_range_km'][:]
    counts = f['accepted_pulses_per_channel'][:]
    start = f.attrs['integration_start_utc_s']
with h5py.File(root/'sparse-ambiguity-pilot/diagnostics.h5') as f:
    kernel = f['ambiguity'][:]
    kernel /= kernel.max()
# Track the ridge only around the F-region turn. Use the wider patch for
# convolution so the template is not truncated at the fit boundaries.
ri = np.flatnonzero((r >= 150) & (r <= 360))
fi = np.flatnonzero((freq >= 435.0e6) & (freq <= 438.1e6))
patch = original[np.ix_(ri, fi)]
smoothed = gaussian_filter(patch, (1.2, .8))
x = (freq[fi]-430e6)/1e6
# At every range choose the strongest candidate close to the previous range.
# Start at the turn, then track up and down independently.
mid = np.argmin(abs(r[ri]-250))
center = np.flatnonzero((x > 6.5) & (x < 7.1))
track = np.zeros(len(ri), dtype=int)
track[mid] = center[np.argmax(smoothed[mid, center])]
for direction in (-1, 1):
    end = -1 if direction < 0 else len(ri)
    for i in range(mid+direction, end, direction):
        last = track[i-direction]
        bins = np.arange(max(0,last-5), min(len(fi),last+6))
        # Light continuity penalty suppresses tracks that jump to a noise bin.
        track[i] = bins[np.argmax(smoothed[i,bins]-.0015*abs(bins-last))]
rows = np.arange(len(ri))
ridge = np.zeros_like(patch)
ridge[rows,track] = 1
source = ridge * np.maximum(0, smoothed[rows,track])[:,None]
source *= np.minimum(1, np.minimum(rows, rows[::-1])/30)[:,None]
blur = fftconvolve(source, kernel, mode='same')
template = blur-gaussian_filter(blur, 10)
# Five delay bins and two frequency bins set the minimum core guard.
distance = distance_transform_edt(~ridge.astype(bool), sampling=(1/5,1/2))
protect = np.clip(distance-1, 0, 1)
offset = (np.arange(len(fi))[None,:]-track[:,None])
range_km = r[ri,None]
fit = (range_km>=230)&(range_km<250)&(offset>=4)&(offset<=25)&(protect==1)
held = (range_km>=250)&(range_km<270)&(offset>=4)&(offset<=25)&(protect==1)
opposite = (range_km>=230)&(range_km<270)&(offset<=-4)&(offset>=-25)&(protect==1)
u, v = template[fit], patch[fit]
alpha = max(0., float(np.dot(u,v)/np.dot(u,u)))
# Apply a smooth spatial taper so the correction meets the baseline at zero.
taper = np.clip(np.minimum(range_km-205, 295-range_km)/15, 0, 1)
flanks = np.clip((35-abs(offset))/10, 0, 1)
delta = alpha*template*protect*taper*flanks
candidate = patch-delta
print('amplitude',alpha,'protected-core max change',float(abs(delta[protect==0]).max()),flush=True)
for name, mask in [('fitted right flank',fit),('held-out right flank',held),('opposite flank',opposite)]:
    def rms(z):
        return np.sqrt(np.mean(z[mask]**2))
    print(name,'RMS',float(rms(patch)),float(rms(candidate)),flush=True)
out = original.copy()
out[np.ix_(ri,fi)] = candidate
dest = root/'forward-leakage-pilot'
dest.mkdir(exist_ok=True)
lim = np.array([-.1,.237352796])
with h5py.File(dest/'profile-01-native.h5','w') as f:
    f['signed_linear_excess'] = out
    f['predicted_subtraction_patch'] = delta
    f['patch_frequency_hz'] = freq[fi]
    f['patch_slant_range_km'] = r[ri]
    f['protected_ridge_core'] = protect == 0
    f['ridge_track_frequency_hz'] = freq[fi[track]]
    db = 10*np.log10(np.maximum(1+out,1e-6))
    f['display_index'] = np.rint(np.clip((db-lim[0])/np.diff(lim)[0],0,1)*254).astype('u1')
    f['color_limits_db'] = lim
    f['frequency_hz'] = freq
    f['slant_range_km'] = r
    f['accepted_pulses_per_channel'] = counts
    f.attrs.update(integration_start_utc_s=start,accepted_pulses=counts.sum(),fitted_scale=alpha,
                   ambiguity_model='Ideal 436 MHz code-phase-weighted power kernel')
