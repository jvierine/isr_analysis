"""Retain explicit3D Gaussian angular/range quadrature and IGRF plane images."""
from pathlib import Path
import sys,h5py,numpy as np
root=Path(sys.argv[1])
with h5py.File(root/'all88_rti.h5') as h:angles=h['beam_az_el_deg'][()]
with h5py.File(root/'beam_configuration.h5') as h:width=h['one_way_fwhm_deg'][()]
with h5py.File(root/'flux_geometry.h5') as h:gr=h['range_km'][()];uv=h['uv_km'][()]
p=next((root/'flux_full_calibrated_parts').glob('*.h5'))
with h5py.File(p) as h:off=h['radial_kernel_offsets_km'][()];rw=h['radial_kernel_weights'][()]
chosen=[0,14,29,43,58,72,87];xyz=[];mapped=[];weights=[];nodes=[-np.sqrt(3),0,np.sqrt(3)];gw=[1/6,2/3,1/6]
for b in chosen:
    az,el=np.deg2rad(angles[b]);d=np.array([np.sin(az)*np.cos(el),np.cos(az)*np.cos(el),np.sin(el)])
    te=np.array([-np.sin(az)*np.sin(el),-np.cos(az)*np.sin(el),np.cos(el)]);ta=np.array([np.cos(az),-np.sin(az),0])
    sigma=np.deg2rad(width[b])/np.sqrt(2)/(2*np.sqrt(2*np.log(2)))
    pp=[];qq=[];ww=[]
    for j,(dr,w) in enumerate(zip(off,rw)):
      for ie,de in enumerate(nodes):
       for ia,da in enumerate(nodes):
        v=d+te*np.tan(de*sigma[0])+ta*np.tan(da*sigma[1]);v/=np.linalg.norm(v)
        pp.append((400-dr)*v-400*d)
        k=ie*3+ia;qq.append([np.interp(400-dr,gr,uv[b,:,k,c])-np.interp(400,gr,uv[b,:,4,c]) for c in range(2)])
        ww.append(w*gw[ie]*gw[ia])
    xyz.append(pp);mapped.append(qq);weights.append(ww)
with h5py.File(root/'ambiguity_examples.h5','w') as h:
    h['beam_index']=chosen;h['enu_offset_km']=xyz;h['mapped_uv_offset_km']=mapped;h['power_weights']=weights
    h.attrs['model']='Finite angular Gaussian TxRx product using archived expanded-array one-way widths, receiver/code range power response spectrally averaged with1500Hz Gaussian width.3point Gaussian quadrature per angular axis.400km slant range example. Not a measured antenna sidelobe pattern.'
print('AMBIGUITY_3D_EXAMPLES_COMPLETE',flush=True)
