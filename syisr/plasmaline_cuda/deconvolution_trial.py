"""CPU pilot on saved minute spectra with the phase-weighted ideal power ambiguity."""
import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy import fft


def ambiguity(codes, counts, step, nf):
    """Zero-delay row first, signed delay modulo array length, unshifted Doppler."""
    nt = codes.shape[1]
    radius = (nt - 1) // step
    kernel = np.zeros((2 * radius + 1, nf), np.float32)
    for lag in range(radius + 1):
        shift = lag * step
        overlap = codes[:, :nt-shift] * codes[:, shift:]
        power = abs(fft.rfft(overlap, n=nf, axis=1, workers=4)) ** 2
        average = np.average(power, axis=0, weights=counts)
        row = np.r_[average, average[-2:0:-1]]
        kernel[lag] = row
        kernel[-lag] = row
    kernel /= kernel.sum(dtype=np.float64)
    return kernel


def solve(path, epsilon):
    with h5py.File(path) as f:
        ranges = f['slant_range_km'][:]
        freq = f['rf_frequency_hz'][:]
        valid = np.flatnonzero(f['range_valid'][:])
        assert np.all(np.diff(valid) == 1), 'Noncontiguous range support'
        stop = min(valid[-1]+1, int(np.searchsorted(ranges, 560)))
        first = valid[0]
        measurement = f['whitened_matched_power_ratio'][first:stop]
        assert np.isfinite(measurement).all()
        signs = f['ideal_code_phase_signs'][:].astype(np.float32)
        baud = round(float(f.attrs['sample_rate_hz']) * 10e-6)
        codes = np.repeat(signs, baud, axis=1)
        kernel = ambiguity(codes, f['accepted_phase_counts'][:],
                           int(f.attrs['range_step_samples']), len(freq))
        reference_rows = (ranges >= 650) & (ranges <= 800) & f["range_valid"][:].astype(bool)
        reference_indices = np.flatnonzero(reference_rows)
        reference = np.median(f["whitened_matched_power_ratio"][reference_indices], axis=0)
        if not np.all(np.isfinite(reference) & (reference > 0)):
            raise ValueError("Invalid per-frequency whitening reference")
        count = int(f.attrs['accepted_pulses'])
    # The ideal kernel is stationary. Finite receiver filters make the actual
    # ambiguity frequency dependent. Use the full circular native FFT grid
    # for each receiver independently, before splicing the displayed bands.
    pad = 256
    excess = measurement / reference - 1
    padded = np.pad(excess, ((pad, pad), (0, 0)), mode='reflect')
    response = np.zeros_like(padded)
    radius = len(kernel) // 2
    response[:radius+1] = kernel[:radius+1]
    response[-radius:] = kernel[-radius:]
    transfer = fft.rfft2(response, workers=4)
    observed = fft.rfft2(padded, workers=4)
    inverse = transfer.conj() / (abs(transfer)**2 + epsilon**2)
    fy = fft.fftfreq(len(response)).astype(np.float32)[:, None]
    fx = fft.rfftfreq(len(freq)).astype(np.float32)[None, :]
    outputs = [excess]
    psfs = []
    for sigma in (2,):
        gain = inverse * np.exp(-2 * np.pi**2 * ((5 * fy)**2 + (sigma * fx)**2))
        effective = gain * transfer
        psfs.append(fft.fftshift(fft.irfft2(effective, workers=4)))
        outputs.append(fft.irfft2(observed * gain, workers=4)[pad:-pad].copy())
        print(path.parent.name, 'sigma', sigma, 'max gain', float(abs(gain).max()),
              'target transfer relative RMS error',
              float(np.linalg.norm(effective-np.exp(-2*np.pi**2*((5*fy)**2+(sigma*fx)**2))) /
                    np.linalg.norm(np.exp(-2*np.pi**2*((5*fy)**2+(sigma*fx)**2)))), flush=True)
    return ranges[first:stop], freq, count, outputs, psfs, kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epsilon', type=float, default=0.01)
    parser.add_argument('--minutes', type=int, default=3)
    args = parser.parse_args()
    for minute in range(args.minutes):
        start = 1795564800 + 60 * minute
        a, b = [solve(args.root / str(start) / str(center) / 'matched-step2us.h5',
                      args.epsilon) for center in (436000000, 444000000)]
        assert np.array_equal(a[0], b[0])
        select = (a[1] < 440e6, b[1] >= 440e6)
        freq = np.r_[a[1][select[0]], b[1][select[1]]]
        assert np.allclose(np.diff(freq), np.diff(a[1])[0])
        rows = a[0] <= 500
        for j, name in enumerate(('whitened', 'deconvolved')):
            dest = args.output / name
            dest.mkdir(exist_ok=True, parents=True)
            values = np.column_stack((a[3][j][:, select[0]], b[3][j][:, select[1]]))[rows]
            # Signed excess is saved in linear units. Rendering uses the dB
            # equivalent near unit background, with display-only saturation.
            with h5py.File(dest / f'profile-{minute+1:02}-native.h5', 'w') as f:
                f['signed_linear_excess'] = values
                lim = np.array([-0.1, 0.237352796])
                db = 10*np.log10(np.maximum(1+values, 1e-6))
                f['display_index'] = np.rint(np.clip((db-lim[0])/np.diff(lim)[0],0,1)*254).astype('u1')
                f['color_limits_db'] = lim
                f['frequency_hz'] = freq
                f['slant_range_km'] = a[0][rows]
                f['accepted_pulses_per_channel'] = [a[2], b[2]]
                if j:
                    for center, channel in [(436, a), (444, b)]:
                        f.create_dataset(f'effective_psf_{center}', data=channel[4][j-1], compression='lzf')
                f.attrs.update(integration_start_utc_s=start, accepted_pulses=a[2]+b[2],
                               target_sigma_delay_bins=5*j, target_sigma_doppler_bins=2*j, epsilon=args.epsilon,
                               model='Phase-weighted ideal rectangular-baud power ambiguity, without receiver whitening transfer. Per-frequency median reference over 650-800 km per receiver. Range reflect padding. Separate receiver inversions.')


if __name__ == '__main__':
    main()
