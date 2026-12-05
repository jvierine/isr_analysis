"""All-beam check around requested event, plus one following-night zenith file."""
import os
from pathlib import Path
from datetime import datetime,timezone,timedelta
import subprocess,sys
import numpy as np,h5py
from mpi4py import MPI
comm=MPI.COMM_WORLD
binary,root=Path(sys.argv[1]),Path(sys.argv[2])
tz=timezone(timedelta(hours=8))
start=datetime(2023,3,12,20,20,tzinfo=tz).timestamp()
stop=datetime(2023,3,12,21,20,tzinfo=tz).timestamp()
with h5py.File(root/'inventory.h5') as h:
    files=[s.decode() if isinstance(s,bytes) else s for s in h['file_paths'][()]]
    bounds=h['time_bounds_utc'][()];angles=h['beams_az_el_deg'][()]
files=[f for f,(a,b) in zip(files,bounds) if b>=start and a<stop]
parts=root/'pilot_allbeams';parts.mkdir(exist_ok=True)
errors=[]
for j in range(comm.rank,len(files),comm.size):
    f=Path(files[j]);out=parts/(f.name+'.h5')
    p=subprocess.run([str(binary),'reduce',str(f),str(out),str(start),str(stop),'131','all'],capture_output=True,text=True)
    print(p.stdout,p.stderr,flush=True)
    if p.returncode:errors.append((str(f),p.stderr))
all_errors=comm.allgather(errors)
if any(all_errors):
    if comm.rank==0:print(all_errors,flush=True)
    raise SystemExit(1)
if comm.rank:sys.exit(0)
times=np.arange(start+30,stop,60)
nr=1321;nb=len(angles);nt=len(times)
signal=np.zeros((nt,nb,nr));total=np.zeros_like(signal);noise=np.zeros((nt,nb));count=np.zeros((nt,nb));mean_t=np.zeros((nt,nb))
for f in files:
    with h5py.File(parts/(Path(f).name+'.h5')) as h:
        t=h['time_unix_UTC_s'][()];a=h['beam_az_el_deg'][()];n=h['pulse_count'][()]
        for j,(tt,aa,nn) in enumerate(zip(t,a,n)):
            it=int(round((tt-start-30)/60));ib=int(np.argmin(np.sum((angles-aa)**2,axis=1)))
            assert np.linalg.norm(angles[ib]-aa)<1e-6
            count[it,ib]+=nn;noise[it,ib]+=h['decoded_noise_power'][j]*nn
            signal[it,ib]+=h['signed_signal'][j]*nn;total[it,ib]+=h['mean_total_power'][j]*nn
            mean_t[it,ib]+=h['actual_mean_pulse_time_utc'][j]*nn
        r=h['range_km'][()];edge=h['boundary_missing_kernel_l1_fraction'][()]
with np.errstate(invalid='ignore',divide='ignore'):
    signal/=count[:,:,None];total/=count[:,:,None];noise/=count;mean_t/=count
with h5py.File(root/'pilot_allbeams.h5','w') as h:
    h['time_unix_UTC_s']=times;h['beam_az_el_deg']=angles;h['range_km']=r;h['pulse_count']=count
    h['decoded_noise_power']=noise;h['actual_mean_pulse_time_utc']=mean_t
    h['boundary_missing_kernel_l1_fraction']=edge
    h.create_dataset('signed_signal',data=signal,compression='gzip',shuffle=True)
    h.create_dataset('mean_total_power',data=total,compression='gzip',shuffle=True)
    h.attrs['purpose']='Check whether confirmed12March event is off zenith before inversion; no morphology imposed.'
print('PILOT_ALL88_COMPLETE',count.min(),count.max(),flush=True)
# GIF caption says13March20:50. Independently inspect a nearby following-night
# file without replacing the user-confirmed12March interval.
other=root.parent/'20230313_comparison';other.mkdir(exist_ok=True)
source=Path(os.environ['DATA_ROOT']+'/L0/2023/Barker/20230313/2023_03_13_17_29_09.dat1-1-9')
a=datetime(2023,3,13,20,0,tzinfo=tz).timestamp();b=datetime(2023,3,13,21,30,tzinfo=tz).timestamp()
subprocess.run([str(binary),'reduce',str(source),str(other/'zenith_rti.h5'),str(a),str(b),'131'],check=True)
import shutil
shutil.copy2(root/'inverse_filter_validation.h5',other/'inverse_filter_validation.h5')
subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_qa.py')),str(other)],check=True)
