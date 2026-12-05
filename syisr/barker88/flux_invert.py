"""Finite-beam/range flux-tube relative-depletion inversion, MPI by frame.

The unknown is one cross-field plane, constant along dated IGRF field lines.
The three-dimensional response is integrated over angular/radial quadrature.
No absolute density inference. High positive echoes receive robust low weight.
"""
from pathlib import Path
import sys,json,os
import h5py,numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from mpi4py import MPI
wide=os.environ.get('SYISR_BEAM_MODE')=='wide2'
suffix='_2deg' if wide else ''
minimum_background_snr=float(os.environ.get('SYISR_MIN_BACKGROUND_SNR','3'))
assert np.isfinite(minimum_background_snr) and minimum_background_snr>0
comm=MPI.COMM_WORLD;root=Path(sys.argv[1]);mode=sys.argv[2] if len(sys.argv)>2 else 'pilot'
with h5py.File(root/'all88_rti.h5') as h:
    times=h['time_unix_UTC_s'][()];ranges=h['range_km'][()];angles=h['beam_az_el_deg'][()]
with h5py.File(root/f'flux_geometry{suffix}.h5') as h:
    gr=h['range_km'][()];uv=h['uv_km'][()];height=h['altitude_km'][()];aspect=h['aspect_from_perpendicular_deg'][()]
# Keep all beams. Ignore low-SNR bottomside/noise-only topside in morphology fit.
ri=np.flatnonzero((ranges>=180)&(ranges<=1100))[::2];rr=ranges[ri]
uvc=np.array([[np.interp(rr,gr,uv[b,:,4,d]) for d in range(2)] for b in range(88)]).transpose(0,2,1)
hc=np.array([np.interp(rr,gr,height[b,:,4]) for b in range(88)])
# Receiver+code power ambiguity including a provisional thermal spectral width.
with h5py.File(root/'qa.h5') as h:
    power=h['spectrally_averaged_range_power_response'][2,0];ar=h['adc_time_us'][()]
center=int(np.argmax(power));delta=(ar-ar[center])*.149896229
radial=np.arange(-60.,60.01,3.);rw=np.array([power[(delta>=d-1.5)&(delta<d+1.5)].sum() for d in radial]);rw/=rw.sum()
sel=rw>2e-4;radial=radial[sel];rw=rw[sel];rw/=rw.sum()
angular=np.outer([1/6,2/3,1/6],[1/6,2/3,1/6]).ravel()

def build(step):
    lo=np.floor(uvc.reshape(-1,2).min(axis=0)/step)*step-40
    hi=np.ceil(uvc.reshape(-1,2).max(axis=0)/step)*step+40
    def axis(a,b,c,d):
        return np.unique(np.r_[a,np.arange(a,min(c,b),8.),np.arange(max(a,c),min(d,b)+step/2,step),np.arange(max(a,d),b,8.),b])
    x=axis(lo[0],hi[0],-200.,200.);y=axis(lo[1],hi[1],-250.,400.)
    rows=[];cols=[];vals=[];nrow=88*len(rr)
    injected=np.zeros((nrow,4));widths=np.array([2.,4.,8.,16.])
    for b in range(88):
      for j,(off,weight) in enumerate(zip(radial,rw)):
        source_r=rr-off
        for k,w in enumerate(angular):
          q=np.stack([np.interp(source_r,gr,uv[b,:,k,d]) for d in range(2)],axis=1)
          injected[b*len(rr):(b+1)*len(rr)]+=.8*np.exp(-4*np.log(2)*((q[:,0,None]/widths)**2+(q[:,1,None]/(2*widths))**2))*weight*w
          ii=np.stack([np.searchsorted(x,q[:,0],side='right')-1,np.searchsorted(y,q[:,1],side='right')-1],axis=1)
          ii[:,0]=np.clip(ii[:,0],0,len(x)-2);ii[:,1]=np.clip(ii[:,1],0,len(y)-2)
          f=np.stack([(q[:,0]-x[ii[:,0]])/(x[ii[:,0]+1]-x[ii[:,0]]),(q[:,1]-y[ii[:,1]])/(y[ii[:,1]+1]-y[ii[:,1]])],axis=1)
          valid=(ii[:,0]>=0)&(ii[:,0]<len(x)-1)&(ii[:,1]>=0)&(ii[:,1]<len(y)-1)
          row=b*len(rr)+np.flatnonzero(valid)
          for dx,dy,fac in [(0,0,(1-f[:,0])*(1-f[:,1])),(1,0,f[:,0]*(1-f[:,1])),(0,1,(1-f[:,0])*f[:,1]),(1,1,f[:,0]*f[:,1])]:
            rows.append(row);cols.append(((ii[:,1]+dy)*len(x)+ii[:,0]+dx)[valid]);vals.append((fac*weight*w)[valid])
    A=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(nrow,len(x)*len(y))).tocsr();A.sum_duplicates()
    rowsum=np.asarray(A.sum(axis=1)).ravel();assert rowsum.min()>.99,rowsum.min()
    A=sparse.diags(1/rowsum)@A
    rng=np.random.default_rng(3);p=rng.normal(size=A.shape[1]);q=rng.normal(size=A.shape[0]);assert abs(q@(A@p)-p@(A.T@q))<1e-8
    assert np.max(abs(A@np.ones(A.shape[1])-1))<1e-12
    return A,x,y,injected/rowsum[:,None]

def lap(q,shape):
    a=q.reshape(shape);v=np.zeros_like(a)
    d=(a[1:]-a[:-1])*(2/np.diff(y))[:,None]**2;v[1:]+=d;v[:-1]-=d
    d=(a[:,1:]-a[:,:-1])*(2/np.diff(x))[None,:]**2;v[:,1:]+=d;v[:,:-1]-=d
    return v.ravel()

def solve(A,d,w,shape,lam,niter=150):
    # Bounded depletion0..1, zero-depletion prior. FISTA with a safe Lipschitz
    # bound for the nonnegative normalized spatial response and graph Laplacian.
    selected=w>0
    if not np.any(selected):return np.zeros(A.shape[1])
    A=A[selected].tocsr();d=d[selected];w=w[selected]
    At=A.T.tocsr()
    L=np.max(At@w)+8*lam+.01
    x=np.zeros(A.shape[1]);z=x.copy();t=1.
    for it in range(niter):
        grad=At@(w*(A@z-d))+lam*lap(z,shape)+.01*z
        new=np.clip(z-grad/L,0,1);tn=(1+np.sqrt(1+4*t*t))/2
        z=new+(t-1)/tn*(new-x);x=new;t=tn
    return x

def moving_response(A,it,nx,step):
    # Translate each row's spatial kernel into its moving frame at the two
    # recorded subwindow mean acquisition times. This uses the actual counts,
    # not a uniform60second boxcar. Added grid interpolation is explicit.
    with h5py.File(root/'measurement_time_quadrature.h5') as h:
        dt=h['delta_seconds'][it];tw=h['weights'][it]
    with h5py.File(root/'drift_diagnostic.h5') as h:speed=h.attrs['weighted_median_eastward_m_s']/1000
    if not np.isfinite(speed):raise ValueError('No usable drift estimate')
    rows=np.repeat(np.arange(A.shape[0]),np.diff(A.indptr));beam=rows//len(rr)
    cols=[];vals=[];rout=[]
    for k in range(2):
        u=x[A.indices%nx]-speed*dt[beam,k]
        ix=np.clip(np.searchsorted(x,u,side='right')-1,0,nx-2);f=(u-x[ix])/(x[ix+1]-x[ix])
        for dx,w in [(0,1-f),(1,f)]:
            valid=(ix+dx>=0)&(ix+dx<nx)
            cols.append(((A.indices//nx)*nx+ix+dx)[valid]);rout.append(rows[valid]);vals.append((A.data*w*tw[beam,k])[valid])
    result=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rout),np.concatenate(cols))),shape=A.shape).tocsr()
    return result,speed

if mode=='export_operator':
    if comm.rank==0:
        A,x,y,_=build(2.)
        sparse.save_npz(root/'flux_operator.npz',A)
        print('FLUX_OPERATOR_EXPORTED',A.shape,A.nnz,flush=True)
    sys.exit(0)

if mode=='coverage':
    if comm.rank==0:
        A,x,y,_=build(2.)
        valid=(hc.ravel()>180)&(hc.ravel()<850)
        with h5py.File(root/'expanded_coverage.h5','w') as h:
            h['u_km']=x;h['v_km']=y;h['support']=np.asarray(A.T@valid).reshape((len(y),len(x))).astype('f4')
            h.attrs['interpretation']='Artificial2degree one-way footprint coverage only; not a replacement instrument measurement.'
        print('EXPANDED_COVERAGE_READY',flush=True)
    sys.exit(0)

if mode=='radar_support':
    A,x,y,_=build(2.)
    directory=root/'fixed_support_parts';directory.mkdir(exist_ok=True)
    indices=list(range(comm.rank,len(times),comm.size));masks=[]
    for it in indices:
        with h5py.File(root/'flux_full_calibrated_parts'/f'frame_{it:05d}.h5') as h:w=h['row_weights'][()].ravel()
        masks.append((np.asarray(A.T@(w>0)).reshape(len(y),len(x))>.05).astype('u1'))
    with h5py.File(directory/f'part_{comm.rank:02d}.h5','w') as h:
        h['frame_index']=indices;h.create_dataset('radar_mask',data=np.array(masks),compression='gzip',compression_opts=1)
    comm.Barrier()
    if comm.rank==0:
        with h5py.File(root/'radar_support_mask.h5','w') as h:
            h['u_km']=x;h['v_km']=y;h['time_unix_UTC_s']=times
            target=h.create_dataset('radar_mask',shape=(len(times),len(y),len(x)),dtype='u1',chunks=(1,len(y),len(x)),compression='gzip',compression_opts=1)
            for rank in range(comm.size):
                with h5py.File(directory/f'part_{rank:02d}.h5') as part:
                    for j,it in enumerate(part['frame_index'][()]):target[it]=part['radar_mask'][j]
            h.attrs['geometry']='Unshifted fixed radar angular/range response. Range support may vary with SNR; no acquisition-time drift shift in displayed beam footprint.'
        row=87*len(rr)+int(np.argmin(abs(rr-400)))
        ugrid=np.tile(x,len(y));fixed=float((A.getrow(row)@ugrid)[0])
        comparison=[]
        for it in [379,380,381]:
            shifted,_=moving_response(A,it,len(x),2.)
            comparison.append([it,fixed,float((shifted.getrow(row)@ugrid)[0])])
        with h5py.File(root/'radar_support_mask.h5','a') as h:
            h['fixed_vs_advected_u_centroid_km']=comparison
            h['fixed_vs_advected_u_centroid_km'].attrs['columns']='frame_index,fixed_radar_centroid_u_km,advected_constraint_centroid_u_km'
        print('FIXED_RADAR_SUPPORT_COMPLETE',comparison,flush=True)
    sys.exit(0)

# Time/height background: robust65th percentile of range-squared SNR across
# all88 pointings in20km altitude bins. It defines the relative echo reference,
# not a claim of electron-density calibration. Retain it for sensitivity checks.
hb=np.arange(150.,951.,20.)
peak_calibration=os.environ.get('SYISR_PEAK_POWER_CALIBRATION')
power_gain=None
if comm.rank==0:
    flatheight=hc.ravel()
    with h5py.File(root/'all88_rti.h5',rdcc_nbytes=268435456) as h:
        cube=h['signed_signal'][()][:,:,ri];nc=h['decoded_noise_power'][()]
    def background(gain):
        result=[]
        for it in range(len(times)):
            g=gain[it] if gain.ndim==2 else gain
            z=(cube[it]/nc[it,:,None]/g[:,None]*rr[None,:]**2).ravel();profile=[]
            for ht in hb:
                v=z[(abs(flatheight-ht)<20)&np.isfinite(z)&(z>0)]
                profile.append(np.quantile(v,.65) if len(v)>5 else np.nan)
            p=np.array(profile);valid=np.isfinite(p)
            if not valid.any():p=np.full(len(hb),1.)
            else:p=np.interp(hb,hb[valid],p[valid])
            result.append(p)
        return gaussian_filter1d(np.array(result),2,axis=0)
    if peak_calibration:
        with h5py.File(peak_calibration) as calibration:power_gain=calibration['relative_power_gain'][()]
        assert power_gain.shape==(88,) and np.all(np.isfinite(power_gain)&(power_gain>0))
        # Convert a power gain into the time-dependent SNR response. The common
        # noise reference cancels in q, leaving P*r^2/(power_gain*background).
        reference_noise=np.nanmedian(nc,axis=1)
        gains=power_gain[None,:]*reference_noise[:,None]/nc
        baseline=background(gains)
    else:
        gains=np.ones(88);baseline=background(gains)
        quiet=(times%86400>=9*3600+40*60)&(times%86400<=10*3600+40*60)
        for b in range(88):
            samples=[]
            for it in np.flatnonzero(quiet):
                snr=cube[it,b]/nc[it,b];reference=np.interp(hc[b],hb,baseline[it])
                good=(hc[b]>250)&(hc[b]<650)&(reference/rr**2>5)&np.isfinite(snr)
                samples.extend((snr[good]*rr[good]**2/reference[good]).tolist())
            if len(samples)<100:raise ValueError(('insufficient quiet gain samples',b,len(samples)))
            gains[b]=np.median(samples)
            if gains[b]<=0:raise ValueError(("nonpositive quiet relative gain",b,gains[b]))
        gains/=np.exp(np.mean(np.log(gains)));baseline=background(gains)
    with h5py.File(root/f'flux_background{suffix}.h5','w') as h:
        h['height_km']=hb;h['range_squared_snr']=baseline;h['relative_beam_gain']=gains
        if power_gain is not None:h['relative_power_gain']=power_gain
        h.attrs['power_peak_calibration']=peak_calibration or ''
        h.attrs['gain_assumption']=('Quiet broad Fregion peak matching under common horizontal peak density and Te/Ti; relative power, no absolute calibration.' if peak_calibration else 'Quiet09:40--10:40UTC Fregion250--650km approximately horizontally uniform; empirical relative response, no absolute calibration.')
    print('BACKGROUND_AND_GAIN_COMPLETE',np.nanmin(gains),np.nanmax(gains),flush=True)
else:baseline=None;gains=None
baseline=comm.bcast(baseline,root=0);gains=comm.bcast(gains,root=0);power_gain=comm.bcast(power_gain,root=0)
frames=([379,339,419]+[i for i in range(len(times)) if i not in [379,339,419]]) if mode=='full' else [int(np.argmin(abs(times-(times[0]//86400*86400+h*3600)))) for h in [12+1/3,12+2/3,13.]]
if comm.rank>=len(frames):sys.exit(0)
step=2.;A,x,y,injected=build(step);shape=(len(y),len(x));support=np.asarray(A.sum(axis=0)).ravel()
outdir=root/(('flux_2deg_parts' if wide else 'flux_full_calibrated_parts') if mode=='full' else ('flux_pilot_2deg_parts' if wide else 'flux_pilot_calibrated_parts'));outdir.mkdir(exist_ok=True)
print('RESPONSE_READY',comm.rank,A.shape,A.nnz,flush=True)
if comm.rank==0:
    rng=np.random.default_rng(23);recovery=[]
    for j,width in enumerate([2.,4.,8.,16.]):
        data=injected[:,j]+rng.normal(0,.1,A.shape[0])
        fit=solve(A,data,np.full(A.shape[0],100.),shape,100.,300)
        cx=np.argmin(abs(x));cy=np.argmin(abs(y))
        recovery.append([width,float(fit.reshape(shape)[cy,cx]),float(np.max(fit))])
    with h5py.File(root/f'flux_resolution_tests{suffix}.h5','w') as h:
        h['injected_fwhm_km_center_recovery_peak_recovery']=recovery
        h['u_km']=x;h['v_km']=y
        h.attrs['test']='Continuous Gaussian cavities integrated over angular/radial response, independent of inversion pixel basis. Peak depletion0.8, east FWHM2/4/8/16km and vertical FWHM twice east. Independent0.1 relative-echo noise. Fixedlambda100; optimistic known beam and drift-free model.'
    print('RESOLUTION_INJECTIONS',recovery,flush=True)
for it in frames[comm.rank::comm.size]:
    if mode=='full' and (outdir/f'frame_{it:05d}.h5').exists():
        try:
            with h5py.File(outdir/f'frame_{it:05d}.h5') as check:assert 'interpretation' in check.attrs and 'predicted_snr' in check and check.attrs.get('minimum_background_snr',3)==minimum_background_snr and check.attrs.get('power_peak_calibration','')==(peak_calibration or '')
            continue
        except (OSError,AssertionError):
            (outdir/f'frame_{it:05d}.h5').rename(outdir/f'frame_{it:05d}.incomplete')
    Ai,speed=moving_response(A,it,len(x),step)
    with h5py.File(root/'all88_rti.h5',rdcc_nbytes=268435456) as h:
        noise=h['decoded_noise_power'][it];raw=h['signed_signal'][it][:,ri];err=h['empirical_pulse_mean_sem'][it][:,ri]
    g_it=gains[it] if gains.ndim==2 else gains
    bg=np.interp(hc.ravel(),hb,baseline[it]).reshape(hc.shape)/rr[None,:]**2*g_it[:,None]
    observed=(raw/noise[:,None]/bg).ravel();sigma=(err/noise[:,None]/bg).ravel()
    valid=np.isfinite(observed)&np.isfinite(sigma)&(bg.ravel()>minimum_background_snr)&(hc.ravel()>180)&(hc.ravel()<850)
    w=np.where(valid,1/np.maximum(sigma,.15)**2,0);w=np.nan_to_num(w)
    # High enhancement is not evidence for an undepleted flux tube. Preserve
    # all observations, but reduce leverage of strongly enhanced measurements.
    w*=np.minimum(1,1/np.maximum(observed,1)**4)
    w=np.nan_to_num(w)
    with h5py.File(root/'beam_configuration.h5') as h:fallback=h['table_undefined_fallback'][()]
    w*=np.repeat(np.where(fallback,.25,1.),len(rr))
    d=np.nan_to_num(1-observed);d=np.clip(d,-10,2)
    beam=np.repeat(np.arange(88),len(rr));hold=beam%5==0
    candidates=[1.,10.,100.]
    if mode=='full' and it not in [339,379,419]:
        chosen=[]
        for p in (root/'flux_pilot_parts').glob('frame_*.h5'):
            with h5py.File(p) as hp:chosen.append(hp.attrs['selected_regularization'])
        candidates=[float(np.median(chosen))]
    scores=[];models=[]
    for lam in candidates:
        if mode=='full' and it not in [339,379,419]:scores.append(float('nan'));continue
        q=solve(Ai,d,w*(~hold),shape,lam)
        pred=1-Ai@q;score=np.average(np.where(valid[hold],np.minimum((pred[hold]-observed[hold])**2,1),0),weights=w[hold]+1e-20)
        scores.append(score);models.append(q)
    best=int(np.argmin(scores));lam=candidates[best]
    q=solve(Ai,d,w,shape,lam,220)
    # All88 beams in final fit; heldout beams only select regularization.
    pred=1-Ai@q
    with h5py.File(outdir/f'frame_{it:05d}.h5','w') as h:
        h['u_km']=x;h['v_km']=y;h['relative_echo']=(1-q).reshape(shape).astype('f4')
        h['measurement_support']=np.asarray(Ai.T@(w>0)).reshape(shape).astype('f4')
        h['observed_relative_echo']=observed.reshape(hc.shape).astype('f4');h['predicted_relative_echo']=pred.reshape(hc.shape).astype('f4')
        h['observed_snr']=(raw/noise[:,None]).astype('f4');h['predicted_snr']=(pred.reshape(hc.shape)*bg).astype('f4');h['range_km']=rr;h['beam_az_el_deg']=angles;h['radial_kernel_offsets_km']=radial;h['radial_kernel_weights']=rw;h['cross_validation_scores']=scores;h['regularization_candidates']=candidates
        h['relative_beam_gain']=power_gain if power_gain is not None else g_it;h['effective_snr_gain']=g_it;h['background_height_km']=hb;h['background_range_squared_snr']=baseline[it]
        h['row_weights']=w.reshape(hc.shape).astype('f4');h['center_ray_uv_km']=uvc
        h.attrs['power_peak_calibration']=peak_calibration or '';h.attrs['gain_convention']='relative power gain with measured-noise SNR conversion' if power_gain is not None else 'relative SNR response';h.attrs['minimum_background_snr']=minimum_background_snr;h.attrs['time_unix_UTC_s']=times[it];h.attrs['grid_step_km']=step;h.attrs['eastward_drift_m_s']=speed*1000;h.attrs['selected_regularization']=lam
        h.attrs['beam_response_case']='2degree one-way sensitivity model' if wide else 'archived expanded array';h.attrs['interpretation']='2D relative depletion constant along IGRF field lines.Adaptive grid2km in central cavity region,8km outside; spacing is not demonstrated spatial resolution.60second integration every30seconds. High positive echoes robustly downweighted.'
        h.attrs['limitations']='Provisional beam model and receiver response; Actual two-subwindow acquisition-time quadrature and fixed inferred eastward drift; independent-frame reconstruction. Added grid interpolation in moving kernel. Drift shear and morphology change within60s omitted. Background and relative beam gains estimated from data under a quiet uniform-Fregion assumption. Sub-beam fidelity not yet established.'
    print('FLUX_FRAME',it,'lambda',lam,'withheld_scores',scores,'supported',int(np.sum(support>.01)),flush=True)
print('FLUX_RANK_DONE',comm.rank,flush=True)
