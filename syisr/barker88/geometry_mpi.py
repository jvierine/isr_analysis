"""Partition expensive dated IGRF ray mapping by beam, then combine HDF5."""
from pathlib import Path
import sys,subprocess,os
import h5py,numpy as np
from mpi4py import MPI
wide=os.environ.get('SYISR_BEAM_MODE')=='wide2'
suffix='_2deg' if wide else ''
comm=MPI.COMM_WORLD;root=Path(sys.argv[1]);binary=sys.argv[2]
if comm.rank==0:
    with h5py.File(root/'inventory.h5') as h:angles=h['beams_az_el_deg'][()]
    with h5py.File(os.environ['SYISR_TABLE_ROOT']+'/SYISR2_430MHz_Gain_Beamwidth.mat') as h:
        values=[]
        for az,el in angles:
            it=int(round((el-20)*10));ip=int(round(az*10))
            values.append([h['Beamwidth_ele'][it,ip],h['Beamwidth_per'][it,ip]])
    values=np.array(values);fallback=~np.isfinite(values).all(axis=1)
    for ib in np.flatnonzero(fallback):values[ib]=[.91/np.sin(np.deg2rad(angles[ib,1])),.885]
    if wide:values[:]=2.
    print('BEAM_TABLE_FALLBACK_INDICES',np.flatnonzero(fallback),flush=True)
    with h5py.File(root/f'beam_configuration{suffix}.h5','w') as h:
        h['one_way_fwhm_deg']=values;h['table_undefined_fallback']=fallback
        h.attrs['model']='Archived SYISR2 expanded array430MHz; nearest0.1degree azimuth/elevation table. Choice of expanded array forMarch2023 is an explicit campaign assumption.'
comm.Barrier()
out=root/f'geometry_archive_extended{suffix}_part_{comm.rank:02d}.h5'
if not out.exists():subprocess.run([binary,str(root/'inventory.h5'),str(out),str(comm.rank),str(comm.size),str(root/f'beam_configuration{suffix}.h5')],check=True)
comm.Barrier()
if comm.rank:sys.exit(0)
with h5py.File(root/f'flux_geometry{suffix}.h5','w') as h:
    for rank in range(comm.size):
        with h5py.File(root/f'geometry_archive_extended{suffix}_part_{rank:02d}.h5') as p:
            if rank==0:
                p.copy('range_km',h);p.copy('reference_ecef_axes',h)
                for key in ['uv_km','altitude_km','aspect_from_perpendicular_deg']:
                    h.create_dataset(key,shape=(88,*p[key].shape[1:]),dtype='f8')
            for j,ib in enumerate(p['beam_index'][()]):
                for key in ['uv_km','altitude_km','aspect_from_perpendicular_deg']:h[key][ib]=p[key][j]
    h.attrs['epoch']=2023+71/365
    h.attrs['symmetry']='Constant relative echo along dated IGRF14 field lines; plane perpendicular to B at400km above Sanya.'
    h.attrs['beam_model']=('Artificial constant2degree one-way Gaussian TxRx footprint sensitivity case.' if wide else 'Archived SYISR2 expanded-array430MHz one-way FWHM at each pointing, Gaussian TxRx product. Array-stage assumption and Gaussian sidelobe approximation remain limitations.')
print('FLUX_GEOMETRY_COMPLETE',flush=True)
from scipy.io import whosmat
for name in ['SYISR1_430MHz_Gain_Beamwidth.mat','SYISR2_430MHz_Gain_Beamwidth.mat']:
    with h5py.File(os.environ['SYISR_TABLE_ROOT']+'/'+name) as table:
        print('BEAM_TABLE',name,[(k,table[k].shape) for k in table if hasattr(table[k],'shape')],flush=True)
