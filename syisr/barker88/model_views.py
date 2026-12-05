"""Measured/predicted RTI exports for exact same beam/range/time samples."""
from pathlib import Path
import sys,h5py,numpy as np
root=Path(sys.argv[1]);beams=[0,14,43,87]
with h5py.File(root/'flux_morphology.h5') as h,h5py.File(root/'rti_comparison.h5','w') as out:
    observed=h['observed_snr'][()];predicted=h['predicted_snr'][()]
    z=[]
    for b in beams:
        z.extend([observed[:,b],np.where(np.isfinite(observed[:,b]),predicted[:,b],np.nan)])
    out['beam_index']=np.repeat(beams,2);out['beam_az_el_deg']=np.repeat(h['beam_az_el_deg'][()][beams],2,axis=0)
    out['time_unix_UTC_s']=h['time_unix_UTC_s'][()];out['range_km']=h['range_km'][()]
    out.create_dataset('signed_snr',data=np.array(z,dtype='f4'),compression='gzip',shuffle=True)
    out.attrs['panel_order']='Measured, predicted pairs for each beam. Full88-beam predictions remain in flux_morphology.h5.'
print('MODEL_RTI_COMPARISON_READY',flush=True)
