"""Compare ordinary and ridge-masked Gaussian subtraction on linear excess power."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

source, output = map(Path, sys.argv[1:])
with h5py.File(source) as f:
    x = f['signed_linear_excess'][:]
    freq = f['frequency_hz'][:]
    r = f['slant_range_km'][:]
    counts = f['accepted_pulses_per_channel'][:]
    start = f.attrs['integration_start_utc_s']
plain = np.empty_like(x)
masked = np.empty_like(x)
support = np.empty_like(x)
ridge_mask = np.zeros_like(x, dtype=bool)
for columns in (freq < 440e6, freq >= 440e6):
    band = x[:, columns]
    smooth = gaussian_filter(band, 10)
    residual = band - smooth
    detection = gaussian_filter(residual, (1, 1))
    quiet = detection[np.ix_((r > 380) & (r < 470),
                             (freq[columns] > freq[columns].min()+2e6) &
                             (freq[columns] < freq[columns].max()-2e6))]
    center = np.median(quiet)
    noise = 1.4826*np.median(abs(quiet-center))
    reject = maximum_filter(detection > center+4*noise, size=(7, 7))
    weight = (~reject).astype('f4')
    density = gaussian_filter(weight, 10)
    background = np.divide(gaussian_filter(band*weight, 10), density,
                           out=smooth.copy(), where=density >= .25)
    plain[:, columns] = residual
    masked[:, columns] = band-background
    support[:, columns] = density
    ridge_mask[:, columns] = reject

# Display dB equivalent around the normalized unit background.
lim = np.array([-.1, .237352796])
for name, z in [('ordinary', plain), ('masked', masked)]:
    dest = output/name
    dest.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest/'profile-01-native.h5', 'w') as f:
        f['signed_linear_excess'] = z
        display = 10*np.log10(np.maximum(1+z, 1e-6))
        f['display_index'] = np.rint(np.clip((display-lim[0])/(lim[1]-lim[0]),0,1)*254).astype('u1')
        f['color_limits_db'] = lim
        f['frequency_hz'] = freq
        f['slant_range_km'] = r
        f['accepted_pulses_per_channel'] = counts
        f.attrs.update(integration_start_utc_s=start, accepted_pulses=counts.sum())
        if name == 'masked':
            f.create_dataset('ridge_excluded_from_background', data=ridge_mask, compression='lzf')
            f.create_dataset('background_support_fraction', data=support, compression='lzf')
# Rank the ridge by the frequency-bin peak at each range, then compare flanks.
tile = (freq > 436.5e6) & (freq < 437.2e6)
rows = np.flatnonzero((r > 220) & (r < 290))
peak = np.flatnonzero(tile)[np.argmax(gaussian_filter(plain, (1,1))[np.ix_(rows,tile)],axis=1)]
for name, z in [('ordinary', plain), ('masked', masked)]:
    print(name, 'ridge median', np.median(z[rows, peak]), 'right flank median',
          np.median(z[rows[:,None],peak[:,None]+np.arange(4,16)]))
