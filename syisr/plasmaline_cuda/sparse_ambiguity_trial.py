"""Fit a boxcar-smoothed sparse inverse to the ideal phase-weighted power PSF."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve
from deconvolution_trial import ambiguity

source, output = map(Path, sys.argv[1:])
with h5py.File(source) as f:
    code = np.repeat(f['ideal_code_phase_signs'][:].astype('f4'), 160, axis=1)
    w = ambiguity(code, f['accepted_phase_counts'][:], 32, 8192)
    r = f['slant_range_km'][:]
    freq = f['rf_frequency_hz'][:]
    m = f['whitened_matched_power_ratio']
    reference = np.median(m[(r >= 650) & (r <= 800)], axis=0)
    noise = m[(r >= 550) & (r <= 640)] / reference - 1
    counts = int(f.attrs['accepted_pulses'])
    start = int(f.attrs['integration_start_utc_s'])
    rows = (r <= 500) & f['range_valid'][:].astype(bool)
    whitened = m[rows] / reference - 1
w = np.roll(w, len(w)//2, axis=0)
w = np.fft.fftshift(w, axes=1)
# Evaluate a wide Doppler window, including the baud-frequency replicas.
w = w[:, 4096-1024:4096+1025].astype('f8')
w /= w.sum()
shape = (w.shape[0]+60, w.shape[1]+32)
padded = np.zeros(shape)
padded[30:-30, 16:-16] = w
box_w = uniform_filter(padded, (5, 3), mode='constant')
target = np.zeros(shape)
i, j = np.array(shape)//2
target[i-2:i+3, j-1:j+2] = 1/15
# Integer native bins approximate 1/T: two bins = 3.90625 kHz.
taps = [(dy, dx) for dy in range(-30, 31, 5) for dx in range(-12, 13, 2)]
design = np.stack([np.roll(box_w, (dy, dx), axis=(0, 1)).ravel() for dy, dx in taps], axis=1)
gram = design.T @ design
rhs = design.T @ target.ravel()
center = np.asarray(taps).T + [[32], [14]]
baseline = np.zeros(shape)
baseline[30:-30, 16:-16] = w
side = target == 0
band = (freq > 433e6) & (freq < 439e6)
def robust_rms(x):
    return 1.4826*np.median(abs(x-np.median(x)))
def metrics(psf):
    normalized = psf / psf.max()
    return float(abs(normalized[side]).max()), float(np.linalg.norm(normalized[side]))
base = metrics(baseline)
print('baseline peak and L2 outside target, relative to peak', base, flush=True)
results = []
for penalty in (0.001, .01, .1, 1, 10):
    a = np.linalg.solve(gram + penalty*gram.diagonal().max()*np.eye(len(taps)), rhs)
    a /= a.sum()
    h = np.zeros((65, 29))
    h[tuple(center)] = a
    h = uniform_filter(h, (5,3), mode='constant')
    psf = (design @ a).reshape(shape)
    filtered = fftconvolve(noise, h, mode='same')
    gain = robust_rms(filtered[32:-32, band])/robust_rms(noise[32:-32, band])
    peak, l2 = metrics(psf)
    results.append((penalty, peak, l2, gain, np.linalg.norm(h), h, psf))
    print('penalty, sidelobe peak, sidelobe L2, held-out RMS gain, white RMS gain', results[-1][:5], flush=True)
output.mkdir(parents=True, exist_ok=True)
with h5py.File(output/'diagnostics.h5', 'w') as f:
    f['ambiguity'] = baseline
    f['target'] = target
    f['delay_us'] = (np.arange(shape[0])-i)*2
    f['doppler_hz'] = (np.arange(shape[1])-j)*16e6/8192
    f['metrics'] = np.array([row[:5] for row in results])
    f['effective_psfs'] = [row[-1] for row in results]
    f['filters'] = [row[-2] for row in results]
    f.attrs.update(model='Ideal power ambiguity, weighted by accepted code phases. Receiver whitening response omitted.',
                   baseline_peak_outside_target=base[0], baseline_l2_outside_target=base[1])
    f['whitened_excess'] = whitened
    f['rf_frequency_hz'] = freq
    f['slant_range_km'] = r[rows]
