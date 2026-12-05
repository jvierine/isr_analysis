"""MPI file distribution; filtering is in native Rust. Data remain HDF5."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import os
import subprocess
import sys
import h5py
import numpy as np
from mpi4py import MPI

comm=MPI.COMM_WORLD
assert comm.size<=16
binary,root=Path(sys.argv[1]),Path(sys.argv[2])
with h5py.File(root/'inventory.h5') as h:
    files=[x.decode() if isinstance(x,bytes) else x for x in h['file_paths'][()]]
    bounds=h['time_bounds_utc'][()]
day=datetime.strptime(root.name,"%Y%m%d").replace(tzinfo=timezone(timedelta(hours=8)))
start=day.replace(hour=17,minute=30).timestamp()
stop=(day+timedelta(days=1)).replace(hour=5).timestamp()
selected=[p for p,(a,b) in zip(files,bounds) if b>=start and a<stop]
parts=root/'zenith_parts';parts.mkdir(exist_ok=True)
errors=[]
for j in range(comm.rank,len(selected),comm.size):
    f=Path(selected[j]);out=parts/(f.name+'.h5')
    # Receiver-delay adoption is explicit and provisional. 131us is the supplied
    # FIR peak; a forward response audit will measure chip/sample alignment.
    command=[str(binary),'reduce',str(f),str(out),str(start),str(stop),'131']
    if (root/'boundary_template.h5').exists():command+=['zenith',str(root/'boundary_template.h5')]
    result=subprocess.run(command,capture_output=True,text=True)
    print('RANK',comm.rank,result.stdout,result.stderr,flush=True)
    if result.returncode:errors.append((str(f),result.stderr))
all_errors=comm.allgather(errors)
if any(all_errors):
    if comm.rank==0:print(all_errors,flush=True)
    raise SystemExit(1)
if comm.rank:
    sys.exit(0)
arrays={k:[] for k in ['time_unix_UTC_s','pulse_count','decoded_noise_power','actual_pulse_time_bounds_utc','mean_total_power','signed_signal','empirical_pulse_mean_sem','maximum_pulse_power']}
range_km=boundary=None
for f in selected:
    with h5py.File(parts/(Path(f).name+'.h5')) as h:
        if len(h['time_unix_UTC_s'])==0:continue
        if range_km is None:range_km=h['range_km'][()];boundary=h['boundary_missing_kernel_l1_fraction'][()]
        else:assert np.array_equal(range_km,h['range_km'][()])
        for k in arrays:arrays[k].append(h[k][()])
assert arrays['time_unix_UTC_s'],'No zenith measurements'
a={k:np.concatenate(v) for k,v in arrays.items()}
times=np.unique(a['time_unix_UTC_s'])
nr=len(range_km)
with h5py.File(root/'zenith_rti.h5','w') as h:
    h['time_unix_UTC_s']=times;h['range_km']=range_km
    h['boundary_missing_kernel_l1_fraction']=boundary
    count=[];noise=[];bounds=[];total=[];signal=[];sem=[];maxima=[]
    for t in times:
        ix=a['time_unix_UTC_s']==t;n=a['pulse_count'][ix];N=n.sum();count.append(N)
        noise.append(np.sum(a['decoded_noise_power'][ix]*n)/N)
        bounds.append([a['actual_pulse_time_bounds_utc'][ix,0].min(),a['actual_pulse_time_bounds_utc'][ix,1].max()])
        mu=(a['mean_total_power'][ix]*n[:,None]).sum(axis=0)/N
        total.append(mu);signal.append(mu-noise[-1])
        within=np.where(n[:,None]>1,a['empirical_pulse_mean_sem'][ix]**2*(n[:,None]-1)*n[:,None],0.)
        pooled=within.sum(axis=0)+(n[:,None]*(a['mean_total_power'][ix]-mu)**2).sum(axis=0)
        sem.append(np.sqrt(pooled/(N*max(1,N-1))))
        maxima.append(a['maximum_pulse_power'][ix].max(axis=0))
    for k,v in [('pulse_count',count),('decoded_noise_power',noise),('actual_pulse_time_bounds_utc',bounds),('mean_total_power',total),('signed_signal',signal),('empirical_pulse_mean_sem',sem),('maximum_pulse_power',maxima)]:
        h.create_dataset(k,data=v,compression='gzip',shuffle=True)
    h.attrs['processing']='Lehtinen2004 code-spectrum inverse and elementary chip matched filter; 1minute UTC bins; signed estimates; pulse-count weighted merging across files.'
    h.attrs['range_origin']='Provisional131us receiver latency subtracted; range alignment still requires finite-FIR and actual-echo validation. No satellite absolute calibration yet.'
    h.attrs['clock']='rawBeijingUTC+8 -> UTC'
    h.attrs['coherent_partial_pulse_corrected']=(root/'boundary_template.h5').exists()
    print('ZENITH_RTI_COMPLETE','minutes',len(times),'pulses',sum(count),flush=True)
