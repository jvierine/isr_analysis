"""Numerical boundaries for direct-beam, east-drift-only lower-altitude gridding."""
import unittest
import numpy as np
from low_altitude import altitude,operator
class LowerAltitudeTests(unittest.TestCase):
 def setUp(self):
  self.ranges=np.arange(100.,301.,2.);self.angles=np.tile([0.,90.],(88,1));self.widths=np.ones((88,2))
 def point(self,e,n,h):
  p=np.array([[e,n,h-.05]])
  for _ in range(4):p[:,2]+=h-altitude(p)
  return p[0]
 def test_cutoff_and_no_northward_extension(self):
  points=np.array([self.point(0,0,200),self.point(0,0,260),self.point(0,10,200)])
  a=operator(points,self.ranges,self.angles,self.widths,0,.1)
  sums=np.asarray(a.sum(axis=1)).ravel();self.assertGreater(sums[0],80);self.assertEqual(sums[1],0);self.assertEqual(sums[2],0)
  gate=np.mod(a.indices,len(self.ranges));self.assertTrue(np.all(altitude(np.column_stack([np.zeros(len(gate)),np.zeros(len(gate)),self.ranges[gate]]))<250))
 def test_drift_is_east_only_and_sign_is_correct(self):
  points=np.array([self.point(-10,0,200),self.point(0,-10,200)])
  a=operator(points,self.ranges,self.angles,self.widths,100,.1)
  sums=np.asarray(a.sum(axis=1)).ravel();self.assertGreater(sums[0],80);self.assertEqual(sums[1],0)
if __name__=='__main__':unittest.main()
