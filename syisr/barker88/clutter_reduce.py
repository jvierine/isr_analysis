"""MPI dwell-mean coherent clutter subtraction on inverse-decoded voltages.

Linear decoding and complex mean subtraction commute. Original reduction is
retained. N/(N-1) restores expected power only for independent pulse voltages;
narrow-spectrum physical echoes can also be suppressed by this projection.
"""
from pathlib import Path
from datetime import datetime,timezone
import sys,json
import h5py,numpy as np
from scipy.signal import fftconvolve
from mpi4py import MPI
comm=MPI.COMM_WORLD
assert comm.size<=16
root=Path(sys.argv[1]); parts=root/'clutter_parts';parts.mkdir(exist_ok=True)
with h5py.File(root/'inventory.h5') as h:files=list(h['file_paths'].asstr()[()])
with h5py.File(root/'inverse_filter_validation.h5') as h:k=h['inverse_kernel'][()]
with h5py.File(root/'boundary_template.h5') as h:v=h['unit_partial_voltage_template'][()]
start=datetime(2023,3,13,9,30,tzinfo=timezone.utc).timestamp();stop=start+11.5*3600
stride=11592;nrange=1321
errors=[]
for j in range(comm.rank,len(files),comm.size):
 try:
    path=Path(files[j]);m=np.memmap(path,dtype='u1',mode='r');assert len(m)%stride==0
    headers=np.ndarray((len(m)//stride,1024),dtype='u1',buffer=m,strides=(stride,1))
    el=np.ndarray((len(headers),),dtype='<u2',buffer=m,offset=858,strides=(stride,)).astype(float)*360/65536
    ix=np.flatnonzero(el>=89.9)
    hh=headers[ix]
    assert np.all(hh[:,13]==23) and np.all(hh[:,12]==3)
    # Arithmetic accepts the audited previous-date hour24 midnight carry.
    epoch=datetime(2023,3,1,tzinfo=timezone.utc).timestamp()
    ticks=hh[:,18].astype(float)+256*hh[:,19].astype(float)
    t=epoch+(hh[:,15].astype(float)-1)*86400+hh[:,14].astype(float)*3600+hh[:,17].astype(float)*60+hh[:,16].astype(float)+ticks*25e-6-8*3600
    valid=(t>=start)&(t<stop);ix=ix[valid];t=t[valid]
    if not len(ix):continue
    iq=np.ndarray((len(headers),nrange,2),dtype='<i4',buffer=m,offset=1024,strides=(stride,8,4))[ix]
    raw=iq[:,:,1].astype(float)+1j*iq[:,:,0]
    raw-=((raw@v)/(v@v))[:,None]*v[None,:]
    y=fftconvolve(raw,k[None,:],axes=1)[:,512:512+nrange]
    minute=np.floor(t/60).astype('i8')
    # Split at beam changes/gaps and UTC minute boundaries. Never estimate one
    # phase-coherent amplitude across scan-separated dwells.
    split=np.flatnonzero((np.diff(t)>.03)|(np.diff(minute)!=0))+1
    groups=np.split(np.arange(len(t)),split)
    power=np.abs(y)**2;N=np.ones(len(t),dtype=int)
    for g in groups:
        if len(g)<2:continue
        z=y[g];power[g]=np.abs(z-z.mean(axis=0))**2*len(g)/(len(g)-1);N[g]=len(g)
    out=parts/(path.name+'.h5')
    with h5py.File(out,'w') as h:
        h['minute']=minute;h['pulse_time_unix_UTC_s']=t;h['coherent_average_N']=N
        ts=np.unique(minute);h['binned_minute']=ts
        h['count']=[np.sum(minute==tm) for tm in ts]
        h.create_dataset('power_sum',data=np.array([power[minute==tm].sum(axis=0) for tm in ts]),compression='gzip')
    print('CLUTTER_REDUCED',path.name,len(t),'N',np.unique(N,return_counts=True),flush=True)
 except Exception as e:errors.append((files[j],str(e)))
errs=comm.allgather(errors)
if any(errs):raise RuntimeError(errs)
comm.Barrier()
if comm.rank:sys.exit(0)
sums={};counts={};allN=[]
for path in files:
    p=parts/(Path(path).name+'.h5')
    if not p.exists():continue
    with h5py.File(p) as h:
        allN.extend(h['coherent_average_N'][()])
        for tm,c,power in zip(h['binned_minute'][()],h['count'][()],h['power_sum'][()]):
            sums[tm]=sums.get(tm,0)+power;counts[tm]=counts.get(tm,0)+int(c)
with h5py.File(root/'zenith_rti.h5') as src,h5py.File(root/'zenith_clutter_rti.h5','w') as h:
    for key in ['time_unix_UTC_s','range_km','boundary_missing_kernel_l1_fraction','pulse_count','decoded_noise_power','actual_pulse_time_bounds_utc']:
        src.copy(key,h)
    minute=np.floor(src['time_unix_UTC_s'][()]/60).astype('i8')
    assert np.array_equal([counts[m] for m in minute],src['pulse_count'][()])
    total=np.array([sums[m]/counts[m] for m in minute]);noise=src['decoded_noise_power'][()]
    h.create_dataset('mean_total_power',data=total,compression='gzip')
    h.create_dataset('signed_signal',data=total-noise[:,None],compression='gzip')
    h.create_dataset('original_signed_signal',data=src['signed_signal'][()],compression='gzip')
    nn,cc=np.unique(allN,return_counts=True);h['coherent_average_N']=nn;h['pulse_counts_by_N']=cc
    h.attrs['method']='Per-dwell complex coherent mean removed from every decoded pulse, then power averaged. N/(N-1) correction assumes pulse-uncorrelated ISR/noise. Singleton groups unchanged. Original signed power retained.'
    h.attrs['limitation']='Physical narrow-Doppler coherent scatter is also suppressed; correlated thermal scatter need not obey white-pulse correction. Provisional receiver delay131us retained.'
    print('CLUTTER_RTI_COMPLETE',len(minute),'minutes','N',list(zip(nn,cc)),flush=True)
