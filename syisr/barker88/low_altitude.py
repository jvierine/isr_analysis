"""Direct beam-space gridding below 250 km, with eastward advection only.

No flux-plane model values or field-line mapping enter this calculation.
The measured range profiles already contain the receiver/code range response.
They are interpolated in slant range, weighted by the archived two-way angular
Gaussian response (truncated at 3 sigma). No northward or vertical gap fill.
Frame-averaged data are placed at frame midpoint; within-frame motion remains
part of the 60-second measurement resolution, not sub-beam resolving power.
"""
from pathlib import Path
import sys
import numpy as np,h5py
from scipy import sparse
LAT=np.deg2rad(18.3492);LON=np.deg2rad(109.6222)
E=np.array([-np.sin(LON),np.cos(LON),0.]);N=np.array([-np.sin(LAT)*np.cos(LON),-np.sin(LAT)*np.sin(LON),np.cos(LAT)]);U=np.array([np.cos(LAT)*np.cos(LON),np.cos(LAT)*np.sin(LON),np.sin(LAT)])
axes=np.array([E,N,U]);ecc=6.6943799901413165e-3;radius=6378.137/np.sqrt(1-ecc*np.sin(LAT)**2);origin=np.array([(radius+.05)*np.cos(LAT)*np.cos(LON),(radius+.05)*np.cos(LAT)*np.sin(LON),(radius*(1-ecc)+.05)*np.sin(LAT)])
def altitude(enu):
 p=np.asarray(enu)@axes+origin;r=np.hypot(p[...,0],p[...,1]);lat=np.arctan2(p[...,2],r*(1-ecc))
 for _ in range(12):
  nn=6378.137/np.sqrt(1-ecc*np.sin(lat)**2);h=r/np.cos(lat)-nn;lat=np.arctan2(p[...,2],r*(1-ecc*nn/(nn+h)))
 return r/np.cos(lat)-6378.137/np.sqrt(1-ecc*np.sin(lat)**2)
def operator(points,ranges,angles,widths,dt,speed):
 # Advection stays on a constant-geodetic-altitude surface. No B dependence.
 source=points.copy();height=altitude(points);source[:,0]+=speed*dt
 for _ in range(3):source[:,2]+=height-altitude(source)
 rows=[];cols=[];weights=[];nr=len(ranges)
 for b,((az,el),width) in enumerate(zip(np.deg2rad(angles),widths)):
  ray=np.array([np.sin(az)*np.cos(el),np.cos(az)*np.cos(el),np.sin(el)])
  te=np.array([-np.sin(az)*np.sin(el),-np.cos(az)*np.sin(el),np.cos(el)]);ta=np.array([np.cos(az),-np.sin(az),0.])
  rr=source@ray;sigma=np.deg2rad(width)/(2*np.sqrt(2*np.log(2))*np.sqrt(2))
  de=np.arctan2(source@te,rr)/sigma[0];da=np.arctan2(source@ta,rr)/sigma[1];dist=de*de+da*da
  j=np.searchsorted(ranges,rr)-1;j=np.clip(j,0,nr-2);f=(rr-ranges[j])/(ranges[j+1]-ranges[j])
  gh=altitude(ranges[:,None]*ray);z0=gh[j];z1=gh[j+1]
  valid=(dist<=9)&(f>=0)&(f<=1)&(z0>=100)&(z1<250)&(height>=100)&(height<250)
  ii=np.flatnonzero(valid);ww=np.exp(-.5*dist[ii])
  for dj,frac in [(0,1-f[ii]),(1,f[ii])]:rows.extend(ii);cols.extend(b*nr+j[ii]+dj);weights.extend(ww*frac)
 return sparse.csr_matrix((weights,(rows,cols)),shape=(len(points),88*nr))
if __name__=='__main__':
 from mpi4py import MPI
 comm=MPI.COMM_WORLD;root=Path(sys.argv[1]);out=root/'low_altitude';out.mkdir(exist_ok=True)
 with h5py.File(root/'all88_rti.h5') as h:
  fullrange=h['range_km'][()];ri=np.flatnonzero(fullrange<=510);ranges=fullrange[ri];angles=h['beam_az_el_deg'][()];times=h['time_unix_UTC_s'][()]
  raw=h['signed_signal'][:,:,ri];noise=h['decoded_noise_power'][()]
 with h5py.File(root/'flux_background.h5') as h:hb=h['height_km'][()];baseline=h['range_squared_snr'][()];gains=h['relative_beam_gain'][()]
 with h5py.File(root/'beam_configuration.h5') as h:width=h['one_way_fwhm_deg'][()]
 with h5py.File(root/'drift_diagnostic.h5') as h:speed=float(h.attrs['weighted_median_eastward_m_s'])/1000
 rays=np.column_stack([np.sin(np.deg2rad(angles[:,0]))*np.cos(np.deg2rad(angles[:,1])),np.cos(np.deg2rad(angles[:,0]))*np.cos(np.deg2rad(angles[:,1])),np.sin(np.deg2rad(angles[:,1]))]);heights=altitude(rays[:,None,:]*ranges[None,:,None])
 observed=np.empty_like(raw);valid=np.zeros(raw.shape,dtype=bool)
 for it in range(len(times)):
  g=gains[it] if gains.ndim==2 else gains;snr=raw[it]/noise[it,:,None];reference=np.interp(heights,hb,baseline[it])
  # Below the existing background's height domain, use local beam samples only.
  for ht in np.arange(100,150,10):
   band=(heights>=ht)&(heights<ht+10);samples=(snr/g[:,None]*ranges[None,:]**2)[band];samples=samples[np.isfinite(samples)&(samples>0)]
   if len(samples)>5:reference[band]=np.quantile(samples,.65)
   else:reference[band]=np.nan
  bg=reference/ranges[None,:]**2*g[:,None];observed[it]=snr/bg
  valid[it]=np.isfinite(observed[it])&(bg>1)&(heights>=100)&(heights<250)
 groups={};points=[];cursor=0
 for name in ['meridian','cross']:
  if name=='meridian':
   data=[]
   for k in range(5):
    with h5py.File(root/f'meridians/meridian_geometry_{k}.h5') as h:data.append(h['enu_km'][()])
   p=np.array(data)
  else:
   with h5py.File(root/'flux_morphology.h5') as h:x=h['u_km'][()];y=h['v_km'][()]
   with h5py.File(root/'meridians/context_geometry.h5') as h:r=h['reference_enu_km'][()];u=h['u_axis'][()];v=h['v_axis'][()]
   xx,yy=np.meshgrid(x,y);p=r+xx[...,None]*u+yy[...,None]*v
  z=altitude(p);select=z<250;ids=np.flatnonzero(select);groups[name]=(p.shape[:-1],ids,cursor,cursor+len(ids));points.append(p.reshape(-1,3)[ids]);cursor+=len(ids)
 points=np.concatenate(points);ops={lag:operator(points,ranges,angles,width,lag*30,speed) for lag in range(-10,11)}
 frames=np.arange(comm.rank,len(times),comm.size);part=out/f'part_{comm.rank}.h5'
 with h5py.File(part,'w') as h:
  h['frame_index']=frames;values=h.create_dataset('relative_echo',(len(frames),len(points)),dtype='f4',compression='gzip',compression_opts=1);flags=h.create_dataset('support_class',values.shape,dtype='u1',compression='gzip',compression_opts=1)
  for j,it in enumerate(frames):
   total=np.zeros(len(points));weight=np.zeros(len(points));coverage=np.zeros(len(points));direct=None
   for lag,op in ops.items():
    jt=it+lag
    if jt<0 or jt>=len(times):continue
    obs=observed[jt].ravel();ok=valid[jt].ravel();robust=ok/np.maximum(np.nan_to_num(obs,nan=1),1)**4
    den=op@robust;num=op@(np.nan_to_num(obs)*robust);cov=op@ok.astype(float);wt=np.exp(-.5*(lag*30/120)**2)
    total+=num*wt;weight+=den*wt;coverage+=cov*wt
    if lag==0:direct=(num,den,cov)
   num,den,cov=direct;known=(cov>.05)&(den>1e-8);filled=(coverage>.1)&(weight>1e-8)
   z=np.where(known,num/np.maximum(den,1e-20),total/np.maximum(weight,1e-20));flag=np.where(known,3,np.where(filled,4,0)).astype('u1');values[j]=np.where(flag,np.clip(z,0,1),np.nan);flags[j]=flag
  print('LOW_ALTITUDE_PART',comm.rank,len(frames),flush=True)
 comm.Barrier()
 if comm.rank==0:
  with h5py.File(out/'beam_drift_only.h5','w') as h:
   h['time_unix_UTC_s']=times;h.attrs['cutoff_altitude_km']=250.;h.attrs['prior']='Below250km: direct finite beam footprints and horizontal eastward drift only; no flux-plane model or field-line extension. Gaussian temporal sigma120s +/-300s. Frame midpoint approximation for60s integrated data.';h.attrs['support_classes']='0 unsupported;3 current beam footprint;4 drift-filled beam footprint';h.attrs['eastward_drift_m_s']=speed*1000
   for name,(shape,ids,start,end) in groups.items():
    group=h.create_group(name);group['shape']=shape;group['flat_index']=ids
    v=group.create_dataset('relative_echo',(len(times),len(ids)),dtype='f4',compression='gzip',compression_opts=1);c=group.create_dataset('support_class',v.shape,dtype='u1',compression='gzip',compression_opts=1)
    for rank in range(comm.size):
     with h5py.File(out/f'part_{rank}.h5') as part:
      fi=part['frame_index'][()];v[fi]=part['relative_echo'][:,start:end];c[fi]=part['support_class'][:,start:end]
  print('LOW_ALTITUDE_COMPLETE',len(times),len(points),flush=True)
