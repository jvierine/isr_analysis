"""FIR/decoder range audit and signed zenith plotting arrays; run via Slurm.
Scientific response calculation only; labels and plot layout live in Rust.
"""
import os
from pathlib import Path
import json,hashlib
import sys
import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import fftconvolve

root=Path(sys.argv[1])
with h5py.File(root/'inverse_filter_validation.h5') as h:
    kernel=h['inverse_kernel'][()]; offsets=h['inverse_offsets_samples'][()].astype(int)
    validation=json.loads(h['metadata_json'][()].tobytes())
code=np.array([1,1,1,1,1,-1,-1,1,1,-1,1,-1,1])
wave=np.repeat(code,3).astype(float)
half=-offsets[0]
def inverse(raw):return fftconvolve(raw,kernel,mode='full')[half:half+len(raw)]
def matched(raw):return fftconvolve(raw,wave[::-1]/len(wave),mode='full')[len(wave)-1:len(wave)-1+len(raw)]

# Supplied response, untouched in HDF5; normalized only for forward calculation.
source=Path(os.environ['SYISR_TABLE_ROOT']+'/ht_0.05_new.mat')
ht=loadmat(source)['ht'].ravel().astype(float)
assert len(ht)==264 and np.isfinite(ht).all()
h=ht/ht.sum()
centroid=np.sum(np.arange(len(h))*h*h)/np.sum(h*h)
gate=466; nsamples=1321
adc=gate+10*np.arange(nsamples)
delays=np.array([667,734,834,1000,1003,1005,1009,2000,5000,9000])
recovery=[]; inverse_profiles=[]; matched_profiles=[]
for delay in delays:
    high=np.zeros(20000)
    high[delay:delay+390]=np.repeat(code,30)
    filtered=fftconvolve(high,h)
    raw=filtered[adc]
    for method in [inverse,matched]:
        out=method(raw)
        k=np.argmax(abs(out)**2)
        y=abs(out[k-1:k+2])**2
        delta=.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2])
        peak=gate+10*(k+delta)
        recovery.append([delay,0 if method is inverse else 1,peak,peak-delay,(peak-delay-131)*.149896229])
    inverse_profiles.append(inverse(raw));matched_profiles.append(matched(raw))

# Actual range--Doppler ambiguity. Ideal code inversion is not a guarantee of
# zero sidelobes for decorrelating thermal scatter or a Doppler-shifted target.
delay=5000
high=np.zeros(20000);high[delay:delay+390]=np.repeat(code,30)
freq=np.arange(-6000,6001,250.)
ambiguity=[]
for f in freq:
    field=high*np.exp(2j*np.pi*f*np.arange(len(high))*1e-6)
    raw=fftconvolve(field,h)[adc]
    ambiguity.append([abs(inverse(raw))**2,abs(matched(raw))**2])
ambiguity=np.array(ambiguity)
spectral_widths=np.array([0.,500.,1500.,3000.])
weighted=[]
for sigma in spectral_widths:
    w=(freq==0).astype(float) if sigma==0 else np.exp(-.5*(freq/sigma)**2)
    weighted.append(np.sum(ambiguity*w[:,None,None],axis=0)/w.sum())

with h5py.File(root/(sys.argv[2] if len(sys.argv)>2 else 'zenith_rti.h5')) as h:
    t=h['time_unix_UTC_s'][()];r=h['range_km'][()];edge=h['boundary_missing_kernel_l1_fraction'][()]
    signal=h['signed_signal'][()];noise=h['decoded_noise_power'][()];count=h['pulse_count'][()]
mask=(r>=100)&(r<=1100)
# Retain measured lower gates; expose boundary support rather than hide data.
rr=r[mask];sig=signal[:,mask];snr=sig/noise[:,None]
rsq=sig*rr[None,:]**2
positive=rsq[np.isfinite(rsq)&(rsq>0)]
limits=10*np.log10(np.quantile(positive,[.1,.995]))
with h5py.File(root/(sys.argv[3] if len(sys.argv)>3 else 'qa.h5'),'w') as h5:
    h5['receiver_fir_original']=ht;h5['receiver_tap_time_us']=np.arange(len(ht))
    h5['range_recovery']=recovery
    h5['range_recovery'].attrs['columns']='injected_delay_us,method_inverse0_matched1,recovered_peak_us,combined_effective_delay_us,range_bias_after131us_km'
    h5['injected_delays_us']=delays;h5['adc_time_us']=adc
    h5['injected_inverse_amplitude']=inverse_profiles;h5['injected_matched_amplitude']=matched_profiles
    h5['doppler_frequency_hz']=freq;h5['spectral_width_hz']=spectral_widths
    h5.create_dataset('range_doppler_power_response',data=ambiguity,compression='gzip')
    h5.create_dataset('spectrally_averaged_range_power_response',data=weighted,compression='gzip')
    h5['time_unix_UTC_s']=t;h5['range_km']=rr
    h5['boundary_missing_kernel_l1_fraction']=edge[mask]
    h5.create_dataset('signed_signal',data=sig,compression='gzip',shuffle=True)
    h5.create_dataset('signed_snr',data=snr,compression='gzip',shuffle=True)
    h5['pulse_count']=count;h5['range_squared_power_db_limits']=limits
    h5.attrs['fir_energy_centroid_us']=centroid
    h5.attrs['fir_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    h5.attrs['fir_time_grid']='1us inferred from supplied plot and previous supplier-file audit; .mat contains no explicit time axis. Correspondence to2023 hardware is provisional.'
    h5.attrs['range_origin']='PrimaryRTI subtracts131us. Injection residuals quantify receiver+chip/sample timing conventions. Absolute hardware delay still requires independent target calibration.'
    h5.attrs['noise_and_display']='Nonpositive signed values shown at lowest display color; never stored clipped. Field is an echo proxy, not calibrated density.'
    h5.attrs['inverse_validation_json']=json.dumps(validation)
    print('QA_COMPLETE',validation,'FIR_CENTROID',centroid,'RECOVERY',np.array(recovery),'DB_LIMITS',limits,flush=True)
