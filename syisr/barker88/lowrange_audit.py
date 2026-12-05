"""Coherent single-pulse finite-window voltage inversion, never lag inversion.

Keep all unmeasured pre-gate chip-response samples as unknowns. Receiver and
elementary-chip responses remain in that latent voltage, as in code inversion.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import sys,struct,json
import h5py,numpy as np
from scipy.sparse import diags,csr_matrix
from scipy.linalg import cholesky_banded,cho_solve_banded
from scipy.signal import fftconvolve
root=Path(sys.argv[1]);tz=timezone(timedelta(hours=8))
day=datetime.strptime(root.name,"%Y%m%d").replace(tzinfo=tz)
target=day.replace(hour=20,minute=50).timestamp()
with h5py.File(root/'inventory.h5') as h:
    bounds=h['time_bounds_utc'][()];i=np.flatnonzero((bounds[:,0]<=target)&(bounds[:,1]>=target))[0]
    path=h['file_paths'].asstr()[i];nf=int(h['file_frames'][i]);stride=int(h['frame_stride_bytes'][i])
    dt=(bounds[i,1]-bounds[i,0])/(nf-1);first=max(0,int((target-75-bounds[i,0])/dt))
with h5py.File(root/'inverse_filter_validation.h5') as h:
    kernel=h['inverse_kernel'][()];half=int(-h['inverse_offsets_samples'][0])
raw=[];times=[]
with open(path,'rb') as f:
    f.seek(first*stride)
    while True:
        head=f.read(1024)
        if not head:break
        assert struct.unpack_from('<I',head)[0]==0xaaaa5555
        timestamp=datetime(2000+head[13],head[12],head[15],head[14],head[17],head[16],tzinfo=tz).timestamp()+struct.unpack_from('<H',head,18)[0]*25e-6
        if timestamp>target+75:break
        el=struct.unpack_from('<H',head,858)[0]*360/65536
        n=struct.unpack_from('<I',head,768)[0]+1
        if el<89.9 or timestamp<target-60:
            f.seek(n*8,1);continue
        q=np.frombuffer(f.read(n*8),dtype='<i4').reshape(n,2)
        raw.append(q[:,1].astype(float)+1j*q[:,0]);times.append(timestamp)
raw=np.array(raw).T;n,p=raw.shape
code=np.array([1.,1,1,1,1,-1,-1,1,1,-1,1,-1,1]);ns=3;history=36
rows=np.repeat(np.arange(n),13);chips=np.tile(np.arange(13),n)
cols=rows-chips*ns+history
A=csr_matrix((np.tile(code,n),(rows,cols)),shape=(n,n+history))
gram=A@A.T
band=np.zeros((history+1,n))
for k in range(history+1):band[k,:n-k]=gram.diagonal(-k)
profiles=[];labels=[];residual=[];recovered=[]
inv=np.array([fftconvolve(raw[:,j],kernel)[half:half+n] for j in range(p)]).T
profiles.append(np.mean(abs(inv)**2,axis=1));labels.append('FFT_inverse_zero_padded')
for strength in [0.,.01,.1,1.]:
    b=band.copy();b[0]+=strength
    chol=cholesky_banded(b,lower=True)
    alpha=cho_solve_banded((chol,True),raw)
    z=A.T@alpha
    # Match the elementary3-sample chip in recovered filtered voltage.
    y=(z[history:history+n-2]+z[history+1:history+n-1]+z[history+2:history+n])/3
    profiles.append(np.r_[np.mean(abs(y)**2,axis=1),np.nan,np.nan]);labels.append(f'finite_voltage_lambda{strength:g}')
    residual.append(np.linalg.norm(A@z-raw)/np.linalg.norm(raw))
    recovered.append(z)
matched=np.array([fftconvolve(raw[:,j],np.repeat(code,3)[::-1]/39)[38:38+n] for j in range(p)]).T
profiles.append(np.mean(abs(matched)**2,axis=1));labels.append('matched_reference_only')
with h5py.File(root/'lowrange_audit.h5','w') as h:
    h['raw_real']=raw.real;h['raw_imag']=raw.imag;h['pulse_time_unix_UTC_s']=times
    h['range_km']=(466+np.arange(n)*10-131)*.149896229
    h['raw_mean_power']=np.mean(abs(raw)**2,axis=1)
    h['raw_coherent_mean_power_diagnostic']=abs(np.mean(raw,axis=1))**2
    h['decoded_mean_power']=profiles
    h['methods']=np.array(labels,dtype=h5py.string_dtype())
    h['finite_matrix_relative_voltage_residual']=residual
    h.attrs['model']='y=W H_code z; z is receiver-filtered elementary-chip complex voltage, including36 unmeasured pre-gate samples. Independent coherent inversion per pulse. No ACF or lag-profile inversion and no coherent-mean subtraction.'
    h.attrs['regularization']='minimum-norm z=A^H(AA^H+lambda I)^-1y; shown lambda0,.01,.1,1. Same chip matched response afterwards.'
    h.attrs['source']=path
    h.attrs['pulse_count']=p
    print('LOWRANGE_AUDIT',p,'rawmax',abs(raw).max(),'residuals',residual,flush=True)
