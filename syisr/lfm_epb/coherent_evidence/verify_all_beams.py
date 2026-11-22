"""Check physical scaling, signed I/O and display-only saturation invariants."""
import argparse,h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args()
with h5py.File(a.root+'/all_beam_assessment.h5') as h,h5py.File(a.root+'/apparent_density.h5') as old:
 names=sorted(k for k in h if k.startswith('beam_'));assert len(names)==11
 np.testing.assert_array_equal(h['display_limits_Ne_m3'][()],[1e10,1e14]);C=h['zenith_coefficient_median_p10_p90'][0]
 negative=0;saturated=0
 for i,name in enumerate(names):
  g=h[name];x=g['common_calibration_Ne_m3'][()];prior=old[name]['apparent_Ne_m3'][()]
  coeff=g.attrs['common_coefficient'];before=old[name].attrs['adopted_coefficient'];np.testing.assert_allclose(x,prior*coeff/before,rtol=1e-12,atol=1e-3,equal_nan=True)
  np.testing.assert_array_equal(g['display_saturated_mask'][()],x>1e14)
  np.testing.assert_allclose(g['coefficient_div10_Ne_m3'][()],x/10,equal_nan=True)
  np.testing.assert_allclose(g['coefficient_mul10_Ne_m3'][()],x*10,equal_nan=True)
  np.testing.assert_array_equal(x<0,old[name]['mean_signal'][()]<0)
  assert g.attrs['beam_number']==i+1;negative+=np.sum(x<0);saturated+=np.sum(x>1e14)
 assert negative>0 and saturated>0
 print('PASS all11 common physical scaling, preserved signed cells',negative,'unclipped above-cap cells',saturated)
