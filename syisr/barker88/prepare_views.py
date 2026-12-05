"""Compact data-only diagnostic exports; no scientific data in Git."""
from pathlib import Path
import sys,h5py,numpy as np
root=Path(sys.argv[1])
with h5py.File(root/'all88_rti.h5') as h,h5py.File(root/'rti_preview.h5','w') as out:
    angles=h['beam_az_el_deg'][()];chosen=np.unique(np.r_[np.linspace(0,87,7).astype(int),np.argmax(angles[:,1])])
    out['beam_index']=chosen;out['beam_az_el_deg']=angles[chosen]
    out['time_unix_UTC_s']=h['time_unix_UTC_s'][()];out['range_km']=h['range_km'][()]
    z=np.array([h['signed_signal'][:,b,:]/h['decoded_noise_power'][:,b][:,None] for b in chosen])
    out.create_dataset('signed_snr',data=z.astype('f4'),compression='gzip',shuffle=True)
print('RTI_PREVIEW',chosen,flush=True)
# Two30second subwindow means retain the actual sampling within each60s frame.
with h5py.File(root/'all88_rti.h5') as h:nt=len(h['time_unix_UTC_s'])+1;centers=h['time_unix_UTC_s'][()]
c=np.zeros((nt,88));ts=np.zeros_like(c)
for path in (root/'all88_parts').glob('*.h5'):
    with h5py.File(path) as h:
        ix=h['bin_beam'][()].astype(int)
        np.add.at(c,(ix[:,0],ix[:,1]),h['count'][()]);np.add.at(ts,(ix[:,0],ix[:,1]),h['time_sum'][()])
with np.errstate(invalid='ignore',divide='ignore'):mean=ts/c
weights=np.stack([c[:-1],c[1:]],axis=-1);weights/=np.maximum(weights.sum(axis=-1,keepdims=True),1)
delta=np.stack([mean[:-1],mean[1:]],axis=-1)-centers[:,None,None];delta=np.nan_to_num(delta)
with h5py.File(root/'measurement_time_quadrature.h5','w') as h:h['delta_seconds']=delta;h['weights']=weights
print('TEMPORAL_QUADRATURE_COMPLETE',flush=True)
