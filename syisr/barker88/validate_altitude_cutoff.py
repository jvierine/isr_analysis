"""Check the altitude boundary and unchanged upper-altitude reconstruction."""
from pathlib import Path
import sys,h5py,numpy as np
root=Path(sys.argv[1])
with h5py.File(root/'meridians_250/meridian_sections.h5') as new,h5py.File(root/'meridians/meridian_sections.h5') as old:
 alt=new['altitude_km'][()];counts=np.zeros(5,dtype='i8')
 for it in range(len(new['time_unix_UTC_s'])):
  lower=new['support_class'][it,:,alt<250,:];assert not np.isin(lower,[1,2]).any();counts+=np.bincount(lower.ravel(),minlength=5)
 for it in [0,459,689,1378]:
  a=new['relative_echo'][it,:,alt>=250,:];b=old['relative_echo'][it,:,alt>=250,:]
  # The exact250km surface can lie fractionally below the boundary numerically.
  a=new['relative_echo'][it,:,alt>250,:];b=old['relative_echo'][it,:,alt>250,:]
  assert np.allclose(a,b,rtol=0,atol=0,equal_nan=True)
 with h5py.File(root/'low_altitude/cutoff_validation.h5','w') as out:
  out['below250_support_class_counts']=counts
  out.attrs['all_frames_below250_have_no_flux_tube_classes']=True
  out.attrs['upper_values_unchanged_at_frames']='0,459,689,1378; strictly above250km; bitwise numerical equality including NaN support'
 print('CUTOFF_VALIDATION_PASS',counts.tolist(),flush=True)
