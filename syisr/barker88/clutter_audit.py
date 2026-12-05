"""Dwell-coherent clutter diagnostic; retain original and residual voltages.

No adaptive range masking or automatic production subtraction. DC projection
uses only consecutive same-pointing pulses, not scan-separated measurements.
"""
from pathlib import Path
import sys
import h5py,numpy as np
from scipy.signal import fftconvolve
root=Path(sys.argv[1])
with h5py.File(root/'lowrange_audit.h5') as h:
    raw=h['raw_real'][()]+1j*h['raw_imag'][()];t=h['pulse_time_unix_UTC_s'][()];r=h['range_km'][()]
with h5py.File(root/'boundary_template.h5') as h:v=h['unit_partial_voltage_template'][()]
with h5py.File(root/'inverse_filter_validation.h5') as h:k=h['inverse_kernel'][()]
raw-=v[:,None]*(v@raw/(v@v))[None,:]
y=fftconvolve(raw,k[:,None],axes=0)[512:512+len(raw)]
groups=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t)>.03)+1)
groups=[g for g in groups if len(g)>=8]
original=[];removed=[];residual=[];n=[]
for g in groups:
    z=y[:,g];mu=z.mean(axis=1)
    original.append(np.mean(abs(z)**2,axis=1));removed.append(abs(mu)**2)
    residual.append(np.mean(abs(z-mu[:,None])**2,axis=1)*len(g)/(len(g)-1));n.append(len(g))
a,b,c=[np.average(x,axis=0,weights=n) for x in [original,removed,residual]]
with h5py.File(root/'clutter_audit.h5','w') as h:
    h['range_km']=r;h['original_power']=a;h['coherent_mean_power']=b;h['dc_projected_unbiased_white_power']=c
    h['dwell_pulse_count']=n;h['pulse_time_unix_UTC_s']=t
    h.attrs['method']='Consecutive-dwell complex mean projection; N/(N-1) correction assumes independent thermal pulse voltages. Diagnostic only; physical narrow-spectrum scatter can also be removed.'
for lo,hi in [(100,150),(150,175),(175,200),(200,225),(225,250),(250,300),(300,400),(400,600)]:
    ix=(r>=lo)&(r<hi)
    print('CLUTTER',lo,hi,'median original/dc-residual dB',10*np.log10(np.median(a[ix])),10*np.log10(np.median(c[ix])),'coherent_fraction',np.median(b[ix]/a[ix]),flush=True)
print('DWELLS',n,flush=True)
