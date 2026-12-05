"""Small, bounded raw-header audit. No voltage filtering on the login node."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import struct
import sys
import h5py
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
assert comm.size <= 16
source, output = map(Path, sys.argv[1:3])
files = sorted(source.glob('*.dat*'), key=lambda f: (f.name.rsplit('-',1)[0], int(f.name.rsplit('-',1)[-1])))
assert files
# First chronology ends05:00 local. Later files include invalid clocks/framing;
# record their exclusion instead of silently normalizing or repairing clocks.
campaign_day=int(sys.argv[3]) if len(sys.argv)>3 else 12
excluded=[];selected=[]
for f in files:
    with f.open('rb') as stream: raw=stream.read(24)
    if raw[12]==3 and raw[15]>=campaign_day+1 and raw[14]>=5:
        excluded.append(str(f))
    else:selected.append(f)
files=selected
BEIJING = timezone(timedelta(hours=8))

def header(b, offset):
    assert len(b)==1024
    u16=lambda o:struct.unpack_from('<H',b,o)[0]
    u32=lambda o:struct.unpack_from('<I',b,o)[0]
    assert u32(0)==0xaaaa5555 and u32(1020)==0xaa5555aa
    t=datetime(2000+b[13], b[12], b[15], b[14], b[17], b[16], tzinfo=BEIJING).timestamp()+u16(18)*25e-6
    assert u16(18)<40000
    assert b[764]==1 and b[36]==0x21 and b[37]>>4==2
    assert u16(988)==390 and u16(668)+1==30 and u16(980)==14000
    return [t,u16(856)*360/65536,u16(858)*360/65536,u16(868)*360/65536,
            u16(870)*360/65536,u32(768),u32(768)+1,100000.,.1,u16(988),
            u16(980),u16(766),u16(668)+1,offset]

results=[]; errors=[]
for i in range(comm.rank,len(files),comm.size):
    path=files[i]
    try:
        with path.open('rb') as f:
            first=header(f.read(1024),0)
            stride=1024+int(first[6])*8
            assert path.stat().st_size%stride==0
            nf=path.stat().st_size//stride
            # More than one complete4pulse x88beam scan, plus file-end timing.
            indices=sorted(set(range(min(512,nf)))|{nf-1})
            rows=[]
            for j in indices:
                f.seek(j*stride); rows.append(header(f.read(1024),j*stride))
            rows=np.array(rows)
            assert np.all(np.diff(rows[:,0])>0)
            dt=np.diff(rows[:min(512,nf),0])
            assert np.max(abs(dt-.014))<1e-4
            results.append((str(path),nf,stride,rows))
            print('FILE',i,path.name,nf,'UTC',datetime.fromtimestamp(rows[0,0],timezone.utc),datetime.fromtimestamp(rows[-1,0],timezone.utc),flush=True)
    except Exception as e:
        errors.append((str(path),repr(e)))
all_errors=comm.allgather(errors)
if any(all_errors):
    if comm.rank==0:print('ERRORS',all_errors,flush=True)
    raise SystemExit(1)
gathered=comm.gather(results,root=0)
if comm.rank==0:
    results=sorted(sum(gathered,[]),key=lambda x:x[3][0,0])
    output.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(output,'w') as h:
        h['excluded_later_morning_files']=np.array(excluded,dtype=h5py.string_dtype())
        h.attrs['first_chronology_scope']='First reduction17:30Mar12--05:00Mar13 Beijing. Later morning requires a separate corrupt-clock/frame audit.'
        h['file_paths']=np.array([x[0] for x in results],dtype=h5py.string_dtype())
        h['file_frames']=[x[1] for x in results]
        h['frame_stride_bytes']=[x[2] for x in results]
        h['time_bounds_utc']=[[x[3][0,0],x[3][-1,0]] for x in results]
        rows=np.concatenate([np.column_stack([np.full(len(x[3]),i),x[3]]) for i,x in enumerate(results)])
        ds=h.create_dataset('sampled_headers',data=rows,compression='gzip')
        ds.attrs['columns']='file_index,time_unix_UTC_s,rx_az_deg,rx_el_deg,tx_az_deg,tx_el_deg,gate_intervals,complex_samples,sampling_Hz,bandwidth_MHz,pulse_us,IPP_us,gate_front_us,baud_us,byte_offset'
        h['beams_az_el_deg']=np.unique(rows[:,2:4],axis=0)
        h.attrs['raw_clock']='Header civil time interpreted as BeijingUTC+8, matching campaign convention; original clock fields recoverable from byte offsets. Products useUTC.'
        h.attrs['layout']='Nheader denotes gate intervals; Nheader+1 complex int32(Q,I) samples per frame. Both header sentinels and adjacent frame stride verified.'
        print('INVENTORY_COMPLETE','files',len(results),'beams',len(h['beams_az_el_deg']),'UTC',h['time_bounds_utc'][()][[0,-1]],flush=True)
