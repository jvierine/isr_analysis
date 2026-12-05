"""MPI relative power cross-calibration from the quiet broad F-region peak.

Range-squared signed power is a density proxy under common quiet Te/Ti and
horizontal peak-density assumptions. Fit broad Chapman profiles robustly to
avoid using a narrow enhanced echo as the F peak. No absolute density scale.
"""
from pathlib import Path
import sys,json
import h5py,numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter,gaussian_filter1d
from mpi4py import MPI
comm=MPI.COMM_WORLD;assert comm.size<=8
root=Path(sys.argv[1]);outdir=root/'peak_crosscal';outdir.mkdir(exist_ok=True)
with h5py.File(root/'all88_rti.h5') as h:
    times=h['time_unix_UTC_s'][()];r=h['range_km'][()];angles=h['beam_az_el_deg'][()]
    # Non-overlapping60second windows: use every other30second-step frame.
    quiet=np.flatnonzero((times%86400>=9*3600+40*60)&(times%86400<10*3600+40*60)&(np.arange(len(times))%2==0))
    start,end=int(quiet.min()),int(quiet.max()+1)
    power=h['signed_signal'][start:end];sem=h['empirical_pulse_mean_sem'][start:end]
with h5py.File(root/'flux_geometry.h5') as h:gr=h['range_km'][()];alt=h['altitude_km'][()][:,:,4]
height=np.arange(200.,751.,5.)
def chapman(h,hm,H):
    z=(h-hm)/H
    return np.exp(.5*(1-z-np.exp(-z)))
def irls_amplitude(data,error,shape):
    w=1/np.maximum(error,1e-12)**2
    a=np.sum(w*shape*data)/np.sum(w*shape**2)
    for _ in range(8):
        residual=(data-a*shape)/error
        robust=np.minimum(1,2/np.maximum(abs(residual),1e-12))
        ww=w*robust;a=np.sum(ww*shape*data)/np.sum(ww*shape**2)
    return a,float(np.sqrt(1/np.sum(ww*shape**2)))
records=[]
for b in range(comm.rank,88,comm.size):
    hh=np.interp(r,gr,alt[b]);valid_height=(height>=hh.min()+10)&(height<=hh.max()-15)
    profile=np.array([np.interp(height,hh,power[i-start,b]*r*r,left=np.nan,right=np.nan) for i in quiet])
    error=np.array([np.interp(height,hh,sem[i-start,b]*r*r,left=np.nan,right=np.nan) for i in quiet])
    med=np.nanmedian(profile,axis=0);scale=np.nanpercentile(med[valid_height],90)
    if not np.isfinite(scale) or scale<=0:raise ValueError(('no positive quiet broad Fregion',b,scale))
    yy=med/scale;ss=np.nanmedian(error,axis=0)/scale
    valid=valid_height&np.isfinite(yy)&np.isfinite(ss)
    smooth=gaussian_filter1d(median_filter(np.nan_to_num(yy),size=7),3)
    search=valid&(height>=230)&(height<=650)
    hm0=float(height[np.flatnonzero(search)[np.argmax(smooth[search])]])
    noise=np.maximum(ss[valid],.04)
    fit=least_squares(lambda p:(np.exp(p[0])*chapman(height[valid],p[1],np.exp(p[2]))-yy[valid])/noise,
        [np.log(max(smooth[search].max(),.1)),hm0,np.log(60)],bounds=([-8,220,np.log(20)],[5,650,np.log(180)]),loss='soft_l1',f_scale=2,max_nfev=150)
    A,hm,H=np.exp(fit.x[0])*scale,float(fit.x[1]),float(np.exp(fit.x[2]));shape=chapman(height[valid],hm,H)
    amplitude=[];amp_error=[];residual=[]
    for p,e in zip(profile,error):
        err=np.maximum(e[valid],.04*scale)
        a,ae=irls_amplitude(p[valid],err,shape);amplitude.append(a);amp_error.append(ae)
        residual.append(float(np.median(abs(p[valid]-a*shape)/err)))
    records.append((b,profile,error,np.array(amplitude),np.array(amp_error),[A,hm,H,float(fit.cost),float(fit.success)],residual))
    print('PEAK_BEAM',b+1,'hm',hm,'H',H,'amp',A,flush=True)
all_records=comm.gather(records,root=0)
if comm.rank:sys.exit(0)
records=sorted([r for part in all_records for r in part],key=lambda r:r[0]);assert len(records)==88
profiles=np.array([r[1] for r in records]);errors=np.array([r[2] for r in records]);amplitudes=np.array([r[3] for r in records]).T
amp_error=np.array([r[4] for r in records]).T;parameters=np.array([r[5] for r in records]);residual=np.array([r[6] for r in records]).T
reference=np.nanmedian(np.where(amplitudes>0,amplitudes,np.nan),axis=1)
ratio=amplitudes/reference[:,None]
train=np.arange(len(quiet))<len(quiet)//2
raw_gain=np.nanmedian(ratio,axis=0)
if np.any(raw_gain<=0):raise ValueError(('unmeasurable Fpeak beam',np.flatnonzero(raw_gain<=0)))
normalization=np.exp(np.mean(np.log(raw_gain)));gain=raw_gain/normalization
train_gain=np.nanmedian(ratio[train],axis=0)/normalization;test_gain=np.nanmedian(ratio[~train],axis=0)/normalization
corrected_peak=amplitudes/gain[None,:]
# Held-out half-hour assessed with gains estimated from the first half-hour.
held=amplitudes[~train]/train_gain[None,:];held_ref=np.nanmedian(held,axis=1)
held_ratio=held/held_ref[:,None]
pre_ratio=ratio[~train];post_spread=np.nanmedian(abs(held_ratio-1));pre_spread=np.nanmedian(abs(pre_ratio-1))
normalized_profiles=np.nanmedian(profiles/reference[None,:,None],axis=1)
with h5py.File(outdir/'power_crosscalibration.h5','w') as h:
    h['beam_az_el_deg']=angles;h['quiet_time_unix_UTC_s']=times[quiet];h['height_km']=height
    h['relative_power_gain']=gain;h['power_correction_factor']=1/gain;h['train_relative_gain']=train_gain;h['heldout_relative_gain']=test_gain
    h['fitted_peak_power_proxy']=amplitudes;h['fitted_peak_formal_error']=amp_error;h['common_peak_reference']=reference
    h['quiet_profile_range_squared_power']=profiles;h['quiet_profile_formal_error']=errors;h['broad_chapman_parameters']=parameters
    h['normalized_median_profiles_before']=normalized_profiles
    h['normalized_median_profiles_after']=normalized_profiles/gain[:,None]
    h['heldout_corrected_peak_ratio']=held_ratio;h['heldout_uncorrected_peak_ratio']=pre_ratio
    h['profile_standardized_median_residual']=residual
    h.attrs['method']='One constant relative power gain per beam from robust broad Fregion peak fits to range-squared signed power in quiet09:40--10:40UTC, using non-overlapping60second windows. Common Te/Ti and approximately equal quiet horizontal peak density are assumptions. Absolute density is not calibrated.'
    h.attrs['profile_model']='Chapman peak with free amplitude, peak height and scale height for each beam quiet median profile. Per-window signed amplitudes fitted with robust IRLS at fixed broad shape; narrow enhancements downweighted.'
    h.attrs['parameter_columns']='peak_amplitude,peak_height_km,scale_height_km,robust_fit_cost,fit_success'
    h.attrs['validation']='First quiet half-hour gains predict second half-hour peak ratios, conditional on broad profile shapes estimated from the full quiet hour; no overlapping integration windows between training and validation. Not an independent validation of horizontal uniformity.'
    h.attrs['heldout_median_absolute_fractional_error_before']=pre_spread
    h.attrs['heldout_median_absolute_fractional_error_after']=post_spread
print('POWER_CROSSCAL_COMPLETE','gains',gain.min(),gain.max(),'heldout_before_after',pre_spread,post_spread,flush=True)
# Explicit corrected signed-power product. Uncertainty and noise scale with the
# same power gain; SNR itself is unchanged by this instrument-unit conversion.
with h5py.File(root/'all88_rti.h5') as src,h5py.File(outdir/'crosscalibrated_power.h5','w') as h:
    for key in ['time_unix_UTC_s','range_km','beam_az_el_deg','pulse_count']:src.copy(key,h)
    h['relative_power_gain']=gain
    for key in ['signed_signal','empirical_pulse_mean_sem']:
        z=src[key][()]/gain[None,:,None]
        h.create_dataset(key,data=z.astype('f4'),compression='gzip',compression_opts=1,shuffle=True)
    h['decoded_noise_power']=src['decoded_noise_power'][()]/gain[None,:]
    h.attrs['calibration']='signed power, noise power and SEM divided by the same empirical relative power gain. Original signed estimates preserved. No absolute electron-density calibration.'
print('CROSSCALIBRATED_POWER_WRITTEN',flush=True)
