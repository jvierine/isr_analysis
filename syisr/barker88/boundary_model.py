"""Coherent boundary localization and physical partial-pulse template tests.

No result here is automatically adopted as a correction. Zero-front ablation
is diagnostic only. Every fitted nuisance waveform and residual is retained.
"""
from pathlib import Path
import sys
import numpy as np,h5py
from scipy.signal import fftconvolve
root=Path(sys.argv[1])
with h5py.File(root/'lowrange_audit.h5') as h:
    raw=h['raw_real'][()]+1j*h['raw_imag'][()];r=h['range_km'][()]
    base=h['decoded_mean_power'][()]
with h5py.File(Path(sys.argv[2]) if len(sys.argv)>2 else root/'qa.h5') as h:
    fir=h['receiver_fir_original'][()];fir=fir/fir.sum()
with h5py.File(root/'inverse_filter_validation.h5') as h:
    kernel=h['inverse_kernel'][()];half=int(-h['inverse_offsets_samples'][0])
def inv(x):return fftconvolve(x,kernel[:,None],axes=0)[half:half+len(x)]
n,p=raw.shape;adc=466+10*np.arange(n)
code=np.array([1.,1,1,1,1,-1,-1,1,1,-1,1,-1,1])
wave=fftconvolve(np.repeat(code,30),fir)
zero_front=raw.copy();zero_front[:64]=0
ablation=np.mean(abs(inv(zero_front))**2,axis=1)
delays=np.arange(-100,401)
templates=np.array([np.interp(adc-delay,np.arange(len(wave)),wave,left=0,right=0) for delay in delays]).T
use=np.arange(64)
# Pick timing from one set of pulse voltages; evaluate waveform agreement on
# the other set. Both stay complex, with one independent amplitude per pulse.
train=raw[:,::2];test=raw[:,1::2]
norm=np.sum(templates[use]**2,axis=0)
cross=templates[use].T@train[use]
improvement=np.sum(abs(cross)**2,axis=1)/np.maximum(norm,1e-100)
j=int(np.argmax(improvement));v=templates[:,j]
amplitude=(v[use]@raw[use])/np.sum(v[use]**2)
model=v[:,None]*amplitude
single_residual=np.linalg.norm((raw-model)[use])/np.linalg.norm(raw[use])
heldout_residual=np.linalg.norm((test-v[:,None]*((v[use]@test[use])/np.sum(v[use]**2)))[use])/np.linalg.norm(test[use])
# A compact physical group of near-range echoes, not free missing voltage.
near_delays=np.arange(0,301,10)
A=np.array([np.interp(adc-delay,np.arange(len(wave)),wave,left=0,right=0) for delay in near_delays]).T
u,s,vh=np.linalg.svd(A[use],full_matrices=False)
ranks=[1,3,6,10,15,20]
profiles=[base[0],ablation,np.mean(abs(inv(raw-model))**2,axis=1)]
labels=['FFT_original','front64_zeroed_DIAGNOSTIC_ONLY','single_physical_partial_pulse_subtracted']
residuals=[];models=[]
for rank in ranks:
    assert s[rank-1]>1e-12
    coefficients=vh[:rank].T@((u[:,:rank].T@raw[use])/s[:rank,None])
    pred=A@coefficients
    residuals.append(np.linalg.norm((raw-pred)[use])/np.linalg.norm(raw[use]))
    profiles.append(np.mean(abs(inv(raw-pred))**2,axis=1))
    labels.append(f'near_range_template_rank{rank}')
    models.append(pred)
with h5py.File(root/'boundary_model.h5','w') as h:
    h['range_km']=r;h['decoded_mean_power']=profiles
    h['methods']=np.array(labels,dtype=h5py.string_dtype())
    h['raw_mean_power']=np.mean(abs(raw)**2,axis=1)
    h['unit_partial_voltage_template']=v
    h['single_template_real']=model.real;h['single_template_imag']=model.imag
    h['single_template_residual_real']=(raw-model).real
    h['single_template_residual_imag']=(raw-model).imag
    h['candidate_delays_us']=delays;h['single_timing_fit_improvement']=improvement
    h['near_template_singular_values']=s;h['near_template_ranks']=ranks
    h['near_template_relative_residuals']=residuals
    h.attrs['best_single_delay_us']=delays[j]
    h.attrs['single_relative_voltage_residual']=single_residual
    h.attrs['heldout_pulse_relative_voltage_residual']=heldout_residual
    h.attrs['status']='Diagnostic coherent partial-pulse fits. Not a validated production correction. No lag-profile inversion, no coherent-mean subtraction.'
    print('BOUNDARY_MODEL','single_delay',delays[j],'relative_residual',single_residual,'heldout',heldout_residual,'ranks',list(zip(ranks,residuals)),flush=True)
    for lo,hi in [(150,200),(200,250),(250,300),(300,400)]:
        ix=(r>=lo)&(r<hi);print(lo,hi,10*np.log10(np.nanmedian(np.array(profiles)[:,ix],axis=1)),flush=True)

# Injection test: fitting the partial nuisance must not alter a fully received
# F-region voltage echo. This tests the complete per-pulse projection+decoder.
np.random.seed(5)
checks=[]
for tau in [1100,1400,2000,3500,5000]:
    target=np.interp(adc-tau,np.arange(len(wave)),wave,left=0,right=0).astype(complex)
    a=(v[use]@target[use])/np.sum(v[use]**2)
    assert abs(a)<1e-14
    combined=target+v*(1e7+2e6j)
    amp=(v[use]@combined[use])/np.sum(v[use]**2)
    corrected=combined-v*amp
    error=np.max(abs(inv(corrected[:,None])-inv(target[:,None])))
    assert error<1e-7,(tau,error)
    checks.append([tau,error])
with h5py.File(root/'boundary_template.h5','w') as h:
    h['unit_partial_voltage_template']=v
    h['fit_indices']=use
    h['injected_f_region_delay_and_max_voltage_error']=checks
    h.attrs['best_single_delay_us']=int(delays[j])
    h.attrs['relative_voltage_residual']=float(single_residual)
    h.attrs['heldout_pulse_relative_voltage_residual']=float(heldout_residual)
    h.attrs['method']='Independent coherent complex amplitude fit per pulse, followed by inverse code filtering. No lag or power-profile inversion. Unit template retains partial coded pulse with supplied receiver FIR.'
    h.attrs['timing']='Fitted partial-template shift is a nuisance alignment, not an independent absolute range calibration.'
print('F_REGION_INJECTION_PRESERVED',checks,flush=True)
