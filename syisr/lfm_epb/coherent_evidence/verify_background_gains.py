"""Independent numerical/I/O invariants for background-only constant gain fits."""
import argparse,h5py,numpy as np
from fit_background_gains import location
p=argparse.ArgumentParser();p.add_argument('file');a=p.parse_args()
rng=np.random.default_rng(42);q=np.r_[np.log(1.7)+rng.normal(0,.015,1000),np.ones(40)*4.];f=np.exp(location(q,np.ones(len(q))));assert abs(f-1.7)<.01
with h5py.File(a.file) as h:
 names=sorted(k for k in h if k.startswith('beam_') and isinstance(h[k],h5py.Group));assert len(names)==11
 t=h['time_unix_s'][()];summary=h['summary'][()]
 for name,row in zip(names,summary):
  g=h[name];before=g['before_Ne_m3'][()];after=g['background_equalized_Ne_m3'][()];factor=g.attrs['relative_multiplier']
  assert factor>0;np.testing.assert_allclose(after,before*factor,rtol=1e-13,atol=1e-3,equal_nan=True);np.testing.assert_array_equal(before<0,after<0)
  fit=g['fit_mask'][()];hold=g['holdout_mask'][()];assert not np.any(fit[t>=1772364600]);assert not np.any(hold[t<1772364600]);assert not np.any(hold[t>=1772365500]);assert not np.any(fit&hold)
  if row[0]==9:assert not row[2] and row[3]==0 and factor==1 and np.isnan(row[7]);np.testing.assert_array_equal(before,after)
  if row[0]==11:assert factor==1;np.testing.assert_array_equal(before,after)
 assert np.nanmax(h['beam_358.0_60.0/background_equalized_Ne_m3'][()])>1e14
 print('PASS robust synthetic gain recovery;11 constant positive multipliers; absolute zenith and unsupportedbeam9 unchanged; noEPB/holdout leakage; signed/unclipped data retained.')
