"""Constant relative gains under an explicit zero-horizontal-gradient assumption.
Only quiet matched geodetic-altitude/time samples enter the fit. The absolute
zenith L2/IRI scale is fixed. No altitude/time correction is applied to data.
"""
import argparse
from pathlib import Path
import h5py,numpy as np

def location(y,w):
    good=np.isfinite(y)&np.isfinite(w)&(w>0);y=y[good];w=w[good]
    if not len(y):return np.nan
    w=np.minimum(w,4*np.median(w));mu=np.median(y)
    for _ in range(50):
        scale=max(.03,1.4826*np.median(abs(y-mu)));r=abs(y-mu)/(1.5*scale);ww=w/np.maximum(1,r)
        new=np.sum(ww*y)/ww.sum()
        if abs(new-mu)<1e-10:break
        mu=new
    return new

def regrid(z,y,target):
    j=np.clip(np.searchsorted(z,target),1,len(z)-1);f=(target-z[j-1])/(z[j]-z[j-1]);return y[:,j-1]*(1-f)+y[:,j]*f,j

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('geometry');a=p.parse_args();root=a.root
    src=h5py.File(root/'all_beam_assessment.h5');names=sorted(k for k in src if k.startswith('beam_'));grid=np.arange(280.,651.,10.)
    data=[]
    for name in names:
        g=src[name];z=g['altitude_km'][()];t=g['time_unix_s'][()];ne=g['common_calibration_Ne_m3'][()]
        snr=g['signal_noise_ratio'][()];mm=g['median_mean_ratio'][()];aspect=g['aspect_from_perpendicular_deg'][()]
        with h5py.File(root/'mean_power'/f'{name}.h5') as h:
            r=h['range_km'][()];sem=h['pulse_sem_signal'][()]
        with h5py.File(root/'apparent_density.h5') as h:tau=h[name]['IRI_Te_Ti'][()]
        sigma=sem*r[None,:]**2*(1+tau)*g.attrs['common_coefficient']
        clean=np.isfinite(ne)&np.isfinite(sigma)&(ne>0)&(sigma>0)&(ne>3*sigma)&(snr>.15)&(snr<5)&(mm>.5)&(mm<1.5)&(np.abs(aspect)[None,:]>3.)
        yy,j=regrid(z,ne,grid);ss,_=regrid(z,sigma,grid);valid=clean[:,j-1]&clean[:,j]&(grid>=z[0])&(grid<=z[-1])
        data.append((t,yy,ss,valid,clean))
    tr,ref,rs,rv,_=data[-1];assert names[-1]=='beam_358.0_90.0'
    fit_time=(tr>=1772362800)&(tr<1772364600);test_time=(tr>=1772364600)&(tr<1772365500)
    out=h5py.File(root/'background_equalized.h5','w');out['height_grid_km']=grid;out['time_unix_s']=tr
    out.attrs['assumption']='Undisturbed F-region background has no horizontal density gradient at matched geodetic altitude and UTC. Relative gain is confounded with real horizontal structure; this assumption is not evidence that physical gradients are absent.'
    out.attrs['method']='One constant multiplier per beam from robust weighted log(reference/beam), zenith fixed1. Reference retains its vertical/time variation and absolute quiet L2/IRI anchor. No altitude-dependent or time-dependent correction applied.'
    out.attrs['selection']='Fit11:00..11:30UTC; independent quiet holdout11:30..11:45UTC; height280..650km on10km common grid. Both interpolation neighbors must pass: signal/noise0.15..5, median/mean0.5..1.5, Ne>3empiricalSEM, abs(local aspect)>3deg. Entire EPB event excluded by time.'
    out.attrs['support_rule']='At least150 matched samples,15minute bins,10height levels and100km height span. Unsupported beam retains prior multiplier1 and is flagged; it is not forced flat.'
    out.attrs['weights']='Inverse sum of fractional pulse-SEM variances, capped at4times median; Huber robust location, MAD floor0.03log units. Working errors; pulse independence and calibrated coverage not established.'
    out.attrs['uncertainty']='Block-resampling spread uses six5minute fit blocks; describes temporal stability only, not absolute or physical-gradient uncertainty. Original zenith coefficient variants and factor10 gain stress remain relevant.'
    out.attrs['display']='Storm log10Ne range10..14, display saturation only; signed and above-cap values preserved.'
    summary=[];rng=np.random.default_rng(2718)
    for i,(name,(t,y,s,valid,clean)) in enumerate(zip(names,data)):
        np.testing.assert_array_equal(t,tr);eligible=valid&rv;fit=eligible&fit_time[:,None];hold=eligible&test_time[:,None]
        yy=np.log(np.maximum(ref,1)/np.maximum(y,1));var=(s/np.maximum(y,1))**2+(rs/np.maximum(ref,1))**2;w=1/np.maximum(var,1e-10)
        n=int(fit.sum());nt=int(np.any(fit,axis=1).sum());levels=grid[np.any(fit,axis=0)];span=np.ptp(levels) if len(levels) else 0.
        supported=n>=150 and nt>=15 and len(levels)>=10 and span>=100
        if i==10:factor=1.;supported=True
        elif supported:factor=float(np.exp(location(yy[fit],w[fit])))
        else:factor=1.
        before=np.log(np.maximum(y,1)/np.maximum(ref,1));after=before+np.log(factor)
        metrics=[]
        for mask in [fit,hold]:
            for residual in [before,after]:metrics.extend([np.median(residual[mask]) if mask.any() else np.nan,np.sqrt(np.mean(residual[mask]**2)) if mask.any() else np.nan])
        boots=[]
        if supported and i!=10:
            blocks=((t-1772362800)//300).astype(int)
            for _ in range(500):
                ids=rng.integers(0,6,6);mult=np.bincount(ids,minlength=6);weight=np.zeros(len(t));q=(blocks>=0)&(blocks<6);weight[q]=mult[blocks[q]]
                ww=w*weight[:,None];use=fit&(ww>0);boots.append(np.exp(location(yy[use],ww[use])))
        interval=np.percentile(boots,[10,90]) if boots else ([factor,factor] if i==10 else [np.nan,np.nan])
        g=out.create_group(name);g.attrs['relative_multiplier']=factor;g.attrs['supported']=int(supported);g.attrs['beam_number']=i+1
        for key in ['azimuth_deg','elevation_deg','common_coefficient']:g.attrs[key]=src[name].attrs[key]
        for key in ['time_unix_s','altitude_km','range_km','median_mean_ratio','signal_noise_ratio','aspect_from_perpendicular_deg']:g[key]=src[name][key][()]
        for key,value in [('before_Ne_m3',src[name]['common_calibration_Ne_m3'][()]),('background_equalized_Ne_m3',src[name]['common_calibration_Ne_m3'][()]*factor),('native_clean_mask',clean),('matched_valid_mask',eligible),('fit_mask',fit),('holdout_mask',hold),('matched_beam_Ne_m3',y),('matched_reference_Ne_m3',ref),('matched_beam_SEM_m3',s),('matched_reference_SEM_m3',rs),('log_residual_before',np.where(eligible,before,np.nan)),('log_residual_after',np.where(eligible,after,np.nan)),('block_resampled_factors',np.array(boots))]:g.create_dataset(key,data=value,compression='gzip',shuffle=True)
        row=[i+1,factor,float(supported),n,nt,len(levels),span,*interval,*metrics];summary.append(row);print('GAIN',row,flush=True)
    out['summary']=summary;out.attrs['summary_columns']='beam,multiplier,supported,fit_cells,fit_times,height_levels,height_span_km,blockP10,blockP90,fit_before_median_log,fit_before_RMS_log,fit_after_median_log,fit_after_RMS_log,hold_before_median_log,hold_before_RMS_log,hold_after_median_log,hold_after_RMS_log'
    # Diagnose remaining horizontal slopes at matched height/time. This is not
    # an additional correction: the adopted maps only use constant multipliers.
    positions=[]
    with h5py.File(a.geometry) as geom:
        for name in names:
            gz=geom[name]['geodetic_lat_lon_alt'][()][:,2];enu=geom[name]['enu_km'][()]
            positions.append(np.column_stack([np.interp(grid,gz,enu[:,0]),np.interp(grid,gz,enu[:,1])]))
    positions=np.array(positions);out['beam_east_north_km_at_height_grid']=positions
    slopes=[]
    for j,time in enumerate(tr):
        if not (fit_time[j] or test_time[j]):continue
        for k,height in enumerate(grid):
            if not 300<=height<=450:continue
            ids=[b for b in range(11) if summary[b][2] and data[b][3][j,k] and rv[j,k]]
            if len(ids)<6:continue
            A=positions[ids,k,:]/100.
            if np.linalg.matrix_rank(A)<2 or np.linalg.cond(A.T@A)>100:continue
            r=np.array([np.log(data[b][1][j,k]/ref[j,k]) for b in ids])
            before=np.linalg.lstsq(A,r,rcond=None)[0]
            after=np.linalg.lstsq(A,r+np.log(np.array(summary)[ids,1]),rcond=None)[0]
            slopes.append([time,height,float(test_time[j]),len(ids),*before,*after])
    out['horizontal_log_slopes_per100km']=np.array(slopes)
    out.attrs['slope_columns']='time_unix_s,height_km,is_holdout,beam_count,before_east,before_north,after_east,after_north'
    out.attrs['slope_method']='Unweighted least-squares log(beam/reference) vs local east/north position per100km, intercept fixed0 by zenith anchor,300..450km, >=6supported clean beams; diagnostic only, no correction applied.'
    out.close();src.close();print('BACKGROUND_GAIN_FIT_COMPLETE',flush=True)
if __name__=='__main__':main()
