"""Fit a symmetric sideband pair to the initial SYISR LP480 integration."""
import argparse
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import brentq, least_squares

from index_recording import basis, ecef, field, geod, phase_table_pointing

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
files = sorted(args.raw.glob("SY_2026_11_16_19_02_52.dat1-1-*"),
               key=lambda p: int(p.name.rsplit("-", 1)[1]))
assert files, "Missing initial LP480 recording"
with files[0].open("rb") as stream:
    samples = int.from_bytes(stream.read(1024)[768:772], "little")
stride = 1024 + (samples + 1) * 8
site = ecef(18.34, 109.62, 0)
date = datetime(2026, 11, 16)
start = 19 * 3600 + 3 * 60 + 59
window = np.hanning(48)
freq = np.fft.fftshift(np.fft.fftfreq(256, 1e-5)) / 1000
response = np.abs(np.fft.fftshift(np.fft.fft(window, 256))) ** 2
response /= response.sum()
ranges = (533 + 235 - 240 - 160 + np.arange(0, samples - 47, 12) * 10) * .149896229
blocks = [[] for _ in range(30)]
pointing = None
for path in files:
    raw = np.memmap(path, dtype="u1", mode="r", shape=(path.stat().st_size // stride, stride))
    for i in range(0, len(raw), 4096):
        chunk = raw[i:i+4096]
        t = (chunk[:,14].astype(float)*3600 + chunk[:,17]*60.0 + chunk[:,16]
             + chunk[:,18:20].copy().view("<u2").ravel()*25e-6)
        if t[0] >= start+1800:
            break
        azel = chunk[:,856:860].copy().view("<u2") * (360/65536)
        use = (t >= start) & (t < start+1800) & (abs(azel[:,1]-53) < .1)
        if not use.any():
            continue
        assert np.all(chunk[use, :4].copy().view("<u4") == 0xaaaa5555)
        assert np.all(chunk[use, 988:990].copy().view("<u2") == 480)
        if pointing is None:
            commanded = azel[use][0]
            pointing = phase_table_pointing(*commanded)
            az, el = np.deg2rad(pointing)
            ray = np.array([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)]) @ basis(18.34,109.62)
            crossing = brentq(lambda r: ray @ field(site+r*ray,date), 500,1200)
            altitude = geod(site+crossing*ray)[2]
            upper = np.searchsorted(ranges,crossing)
            gates = np.r_[upper-1, upper, np.flatnonzero((ranges >= 1248)&(ranges <=1374))]
            fraction = (crossing-ranges[upper-1])/np.diff(ranges)[upper-1]
        assert np.all(azel[use] == commanded)
        iq = chunk[use,1024:1024+samples*8].copy().view("<i4").reshape(-1,samples,2)
        iq = iq[:,:,1]+1j*iq[:,:,0]
        data = iq[:, gates[:,None]*12+np.arange(48)]*window
        power = abs(np.fft.fftshift(np.fft.fft(data,256,axis=-1),axes=-1))**2/(1e5*(window@window))
        cut = (1-fraction)*power[:,0]+fraction*power[:,1]-power[:,2:].mean(axis=1)
        for b in np.unique(ids := ((t[use]-start)//60).astype(int)):
            blocks[b].append(cut[ids==b])
    if t[-1] >= start+1800:
        break
assert all(blocks), "Incomplete integration"
minute = np.stack([np.concatenate(b).mean(axis=0) for b in blocks])
# Median across minute blocks limits the influence of short satellite echoes.
observed = np.median(minute,axis=0)
use = abs(freq) <= 34
def model(p, pair):
    amplitude, width, drift, baseline = p[:4]
    x = freq-drift
    signal = amplitude/(1+(x/width)**2)**2
    if pair:
        height, separation, sigma = p[4:]
        signal += height*(np.exp(-.5*((x-separation)/sigma)**2)+np.exp(-.5*((x+separation)/sigma)**2))
    return baseline + np.convolve(signal, response, mode="full")[128:384]
def solve(y,pair):
    init = [max(y),3,0,0]
    lo, hi = [0,.1,-3,-np.inf], [np.inf,25,3,np.inf]
    if pair:
        lo += [0,10,.15]
        hi += [np.inf,32,5]
    starts = [init+[max(y)*.03,f,1] for f in (13,18,23,28)] if pair else [init]
    return min((least_squares(lambda p: (model(p,pair)-y)[use], x, bounds=(lo,hi))
                for x in starts), key=lambda x:x.cost)
null, pair = solve(observed,False), solve(observed,True)
rng = np.random.default_rng(16)
boot = np.array([solve(np.median(minute[rng.integers(0,30,30)],axis=0),True).x for _ in range(150)])
with h5py.File(args.output,"w") as out:
    out.attrs.update(commanded_az_el=commanded,modeled_az_el=pointing,perpendicular_range_km=crossing,
                     perpendicular_altitude_km=altitude,gate_ranges_km=ranges[gates],interpolation_fraction=fraction,
                     utc_interval="2026-11-16 11:03:59–11:33:59",range_reference="pre-restart provisional 160 us subtraction",
                     fit_parameter_order="core amplitude, core width kHz, drift kHz, baseline, pair amplitude, separation kHz, intrinsic sigma kHz")
    for key,value in dict(frequency_khz=freq,observed_psd=observed,minute_psd=minute,
                          fitted_psd=model(pair.x,True),null_psd=model(null.x,False),
                          parameters=pair.x,bootstrap_parameters=boot,costs=[null.cost,pair.cost]).items():
        out[key]=value
print(commanded, pointing, crossing, altitude, pair.x, null.cost, pair.cost, flush=True)
