"""All88 coherent voltage reduction; 60s windows at30s cadence, MPI by file."""
from pathlib import Path
from datetime import datetime,timezone
import sys
import h5py,numpy as np
from scipy.signal import fftconvolve
from mpi4py import MPI
comm=MPI.COMM_WORLD;assert comm.size<=16
root=Path(sys.argv[1]);parts=root/'all88_parts';parts.mkdir(exist_ok=True)
with h5py.File(root/'inventory.h5') as h:files=list(h['file_paths'].asstr()[()]);angles=h['beams_az_el_deg'][()]
with h5py.File(root/'inverse_filter_validation.h5') as h:k=h['inverse_kernel'][()]
with h5py.File(root/'boundary_template.h5') as h:v=h['unit_partial_voltage_template'][()]
start=datetime(2023,3,13,9,30,tzinfo=timezone.utc).timestamp();stop=start+11.5*3600
stride=11592;nr=1321;r=(466+10*np.arange(nr)-131)*.149896229
keep=(r>=100)&(r<=1100);far=(r>=1750)&(r<=1900)
errors=[]
for jf in range(comm.rank,len(files),comm.size):
 try:
    path=Path(files[jf]);out=parts/(path.name+'.h5')
    if out.exists():continue
    m=np.memmap(path,dtype='u1',mode='r');assert len(m)%stride==0
    nh=len(m)//stride
    hh=np.ndarray((nh,1024),dtype='u1',buffer=m,strides=(stride,1))
    aa=np.ndarray((nh,2),dtype='<u2',buffer=m,offset=856,strides=(stride,2)).astype(float)*360/65536
    assert np.all(hh[:,13]==23) and np.all(hh[:,12]==3)
    epoch=datetime(2023,3,1,tzinfo=timezone.utc).timestamp()
    t=epoch+(hh[:,15].astype(float)-1)*86400+hh[:,14].astype(float)*3600+hh[:,17].astype(float)*60+hh[:,16].astype(float)+(hh[:,18].astype(float)+256*hh[:,19].astype(float))*25e-6-8*3600
    iq=np.ndarray((nh,nr,2),dtype='<i4',buffer=m,offset=1024,strides=(stride,8,4))
    rows=[];sums=[];sums2=[];noises=[];counts=[];mean_t=[]
    for ib,ang in enumerate(angles):
        ix=np.flatnonzero(np.all(abs(aa-ang)<1e-6,axis=1)&(t>=start)&(t<stop))
        if not len(ix):continue
        tt=t[ix];raw=iq[ix,:,1].astype(float)+1j*iq[ix,:,0]
        raw-=((raw@v)/(v@v))[:,None]*v[None,:]
        y=fftconvolve(raw,k[None,:],axes=1)[:,512:512+nr]
        groups=np.split(np.arange(len(ix)),np.flatnonzero(np.diff(tt)>.03)+1)
        power=abs(y)**2
        for g in groups:
            if len(g)>1:power[g]=abs(y[g]-y[g].mean(axis=0))**2*len(g)/(len(g)-1)
        noise=np.median(power[:,far],axis=1)/np.log(2)
        bins=np.floor((tt-start)/30).astype(int)
        for b in np.unique(bins):
            sel=bins==b;z=power[sel][:,keep]
            rows.append([b,ib]);sums.append(z.sum(axis=0));sums2.append((z*z).sum(axis=0));noises.append(noise[sel].sum());counts.append(sel.sum());mean_t.append(tt[sel].sum())
    with h5py.File(out.with_suffix('.tmp'),'w') as h:
        h['bin_beam']=rows;h['sum']=np.array(sums);h['sum2']=np.array(sums2);h['noise_sum']=noises;h['count']=counts;h['time_sum']=mean_t
    out.with_suffix('.tmp').rename(out)
    print('ALL88_FILE',path.name,'rows',len(rows),flush=True)
 except Exception as e:errors.append((files[jf],str(e)))
errs=comm.allgather(errors)
if any(errs):raise RuntimeError(errs)
comm.Barrier()
if comm.rank:sys.exit(0)
nt=int((stop-start)/30);nb=len(angles);nk=keep.sum()
a=np.zeros((nt,nb,nk));b=np.zeros_like(a);noise=np.zeros((nt,nb));count=np.zeros_like(noise);times=np.zeros_like(noise)
for f in files:
 with h5py.File(parts/(Path(f).name+'.h5')) as h:
    ix=h['bin_beam'][()].astype(int)
    cached={key:h[key][()] for key in ['sum','sum2','noise_sum','count','time_sum']}
    for j,(it,ib) in enumerate(ix):
        a[it,ib]+=cached['sum'][j];b[it,ib]+=cached['sum2'][j];noise[it,ib]+=cached['noise_sum'][j];count[it,ib]+=cached['count'][j];times[it,ib]+=cached['time_sum'][j]
# Sliding windows share pulses; do not treat adjacent frames as independent.
a=a[:-1]+a[1:];b=b[:-1]+b[1:];noise=noise[:-1]+noise[1:];times=times[:-1]+times[1:];count=count[:-1]+count[1:]
with np.errstate(invalid='ignore',divide='ignore'):
    a/=count[:,:,None];noise/=count;times/=count
    sem=np.sqrt(np.maximum(0,b/count[:,:,None]-a*a)/np.maximum(1,count[:,:,None]-1))
with h5py.File(root/'all88_rti.h5','w') as h:
 h['time_unix_UTC_s']=start+30+30*np.arange(nt-1);h['beam_az_el_deg']=angles;h['range_km']=r[keep]
 h['pulse_count']=count;h['decoded_noise_power']=noise;h['actual_mean_pulse_time_utc']=times
 for name,z in [('signed_signal',a-noise[:,:,None]),('mean_total_power',a),('empirical_pulse_mean_sem',sem)]:h.create_dataset(name,data=z.astype('f4'),compression='gzip',shuffle=True)
 h.attrs['integration_seconds']=60;h.attrs['step_seconds']=30
 h.attrs['processing']='Coherent partial pulse subtraction, inverse Barker decoding, same-pointing dwell complex mean subtraction, N/(N-1) correction, power averaging. Signed estimates preserved. Adjacent windows overlap50percent.'
 h.attrs['uncertainty']='Empirical pulse SEM ignores residual temporal correlations and is provisional.'
 print('ALL88_COMPLETE',a.shape,'counts',count.min(),count.max(),flush=True)
