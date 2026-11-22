"""Uniform-calibration all-beam comparison, with raw signed values retained.
Empirical calibration envelopes and gain stress scenarios are not confidence bounds.
"""
from pathlib import Path
import argparse,h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('geometry');a=p.parse_args();root=a.root
with h5py.File(root/'apparent_density.h5') as old,h5py.File(a.geometry) as geom,h5py.File(root/'all_beam_assessment.h5','w') as out:
 samples=old['zenith_calibration_samples'][()];coeff=samples[:,-1];C=np.median(coeff);cl,ch=np.percentile(coeff,[10,90]);names=sorted(k for k in old if k.startswith('beam_'))
 out['zenith_coefficient_median_p10_p90']=[C,cl,ch];out['display_limits_Ne_m3']=[1e10,1e14]
 out.attrs['calibration']='Common Cb=Czen/sin(elevation) for every beam. Zenith quiet L2 anchor and IRI Te/Ti. Empirical p10,p90 coefficient spread and separate factor10 gain stress are not confidence intervals.'
 out.attrs['classification']='Persistent-strong descriptive mask: signal/noise>100 and pulse median/mean>0.5; same event11:45..13:45UTC and height250..650km for allbeams. This does not by itself identify coherent scattering.'
 out.attrs['display']='Storm log10 scale10..14; values outside display range retained unchanged. Finite nonpositive power maps to lowest colour. True missing values are distinct.'
 summary=[];sensitivity=[]
 for i,name in enumerate(names):
  src=old[name];t=src['time_unix_s'][()];z=src['altitude_km'][()];mean=src['mean_signal'][()];tau=src['IRI_Te_Ti'][()];mm=src['median_mean_ratio'][()];snr=src['signal_noise_ratio'][()]
  with h5py.File(root/'mean_power'/f'{name}.h5') as h:r=h['range_km'][()];para=h['para'][()]
  sine=np.sin(np.deg2rad(para[7]));nom=mean*r[None,:]**2*(1+tau)*C/sine
  event=(t[:,None]>=1772365500)&(t[:,None]<1772372700)&(z>=250)&(z<=650);persistent=event&(snr>100)&(mm>.5)
  positive=np.where(event&np.isfinite(nom),nom,-np.inf);imax=np.unravel_index(np.argmax(positive),nom.shape);allmax=nom[imax]
  n=persistent.sum();mins=np.any(persistent,axis=1).sum();peak=np.max(nom[persistent]) if n else np.nan
  saturated=event&(nom>1e14);satpersistent=saturated&persistent
  g=out.create_group(name)
  for k,v in [('time_unix_s',t),('altitude_km',z),('range_km',r),('common_calibration_Ne_m3',nom),('coefficient_p10_Ne_m3',nom*cl/C),('coefficient_p90_Ne_m3',nom*ch/C),('coefficient_div10_Ne_m3',nom/10),('coefficient_mul10_Ne_m3',nom*10),('persistent_strong_mask',persistent),('display_saturated_mask',nom>1e14),('median_mean_ratio',mm),('signal_noise_ratio',snr)]:g.create_dataset(k,data=v,compression='gzip',shuffle=True)
  aspect=np.interp(z,geom[name]['geodetic_lat_lon_alt'][()][:,2],geom[name]['aspect_deviation_from_perpendicular_deg'][()]);g['aspect_from_perpendicular_deg']=aspect
  g.attrs['beam_number']=i+1;g.attrs['azimuth_deg']=para[6];g.attrs['elevation_deg']=para[7];g.attrs['common_coefficient']=C/sine
  own=src['calibration_samples'][()];g['matched_L2_calibration_samples']=own
  ownratio=np.median(own[:,-1])/(C/sine) if len(own) else np.nan
  g.attrs['matched_L2_vs_common_coefficient_ratio']=ownratio
  row=[i+1,para[6],para[7],allmax,mm[imax],n,mins,peak,peak/10,np.sum(saturated),np.sum(satpersistent),np.nanmin(abs(aspect[(z>=250)&(z<=650)])),ownratio]
  summary.append(row)
  counts=[]
  for threshold in [10.,30.,100.,300.]:
   test=event&(snr>threshold)&(mm>.5);counts.extend([test.sum(),np.any(test,axis=1).sum()])
  sensitivity.append(counts);print('ALL_BEAM',row,flush=True)
 out['threshold_sensitivity_cells_minutes']=sensitivity;out.attrs['threshold_sensitivity_SNR']=[10.,30.,100.,300.]
 out['summary']=summary;out.attrs['summary_columns']='beam,az_deg,el_deg,allcell_peakNe,peak_median_mean,persistent_cells,persistent_minutes,persistent_peakNe,lower_gain_stress_persistent_peakNe,saturated_cells,saturated_persistent_cells,min_abs_aspect_deg,matchedL2_common_coefficient_ratio'
print('ALL_BEAM_ASSESSMENT_COMPLETE')
