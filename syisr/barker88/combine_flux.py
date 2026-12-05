"""Combine checkpointed flux-frame products into an ordered HDF5 sequence."""
from pathlib import Path
import sys,os,h5py,numpy as np
root=Path(sys.argv[1]);wide=os.environ.get('SYISR_BEAM_MODE')=='wide2';suffix='_2deg' if wide else '';paths=sorted((root/('flux_2deg_parts' if wide else 'flux_full_calibrated_parts')).glob('frame_*.h5'))
with h5py.File(root/'all88_rti.h5') as src:expected=len(src['time_unix_UTC_s'])
assert len(paths)==expected,(len(paths),expected)
with h5py.File(root/f'flux_morphology{suffix}.h5','w') as out:
    for it,path in enumerate(paths):
        with h5py.File(path) as h:
            if it==0:
                for k in ['u_km','v_km','range_km','beam_az_el_deg','radial_kernel_offsets_km','radial_kernel_weights','relative_beam_gain','background_height_km']:h.copy(k,out)
                series_keys=['relative_echo','measurement_support','observed_relative_echo','predicted_relative_echo','observed_snr','predicted_snr','row_weights','background_range_squared_snr']
                if 'effective_snr_gain' in h:series_keys.append('effective_snr_gain')
                for k in series_keys:
                    out.create_dataset(k,shape=(len(paths),*h[k].shape),dtype='f4',chunks=(1,*h[k].shape),compression='gzip',compression_opts=1,shuffle=True)
                out['time_unix_UTC_s']=np.zeros(len(paths));out['selected_regularization']=np.zeros(len(paths))
                for k,v in h.attrs.items():
                    if k not in ['time_unix_UTC_s','selected_regularization']:out.attrs[k]=v
            for k in series_keys:out[k][it]=h[k][()]
            out['time_unix_UTC_s'][it]=h.attrs['time_unix_UTC_s'];out['selected_regularization'][it]=h.attrs['selected_regularization']
    out.attrs['integration_seconds']=60;out.attrs['step_seconds']=30
print('FLUX_SEQUENCE_COMPLETE',len(paths),flush=True)
