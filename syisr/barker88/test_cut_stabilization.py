import unittest
import numpy as np
from cut_stabilization import stabilize,bridge_small_gaps
class CutStabilizationTests(unittest.TestCase):
 def test_narrow_depletion_contrast_and_center_are_retained(self):
  x=np.arange(-40.,41.);y=np.arange(-10.,11.);xx,yy=np.meshgrid(x,y);q=1-.8*np.exp(-4*np.log(2)*(xx/8)**2);m=np.ones_like(q,dtype=bool)
  got=stabilize(q,m,[(q,m),(q,m)],x,y,(np.ones_like(q),np.zeros_like(q)))
  self.assertGreater((1-got[10,40])/.8,.9);self.assertEqual(np.argmin(got[10]),40)
 def test_small_ray_seams_are_reduced_without_filling_unsupported_space(self):
  x=np.arange(-40.,41.);y=np.arange(-10.,11.);xx,yy=np.meshgrid(x,y);q=.7+.06*np.cos(2*np.pi*xx/6);m=np.ones_like(q,dtype=bool);m[:2]=False
  got=stabilize(q,m,[(q,m),(q,m)],x,y,(np.ones_like(q),np.zeros_like(q)))
  self.assertLess(np.std(got[10,10:-10]),.6*np.std(q[10,10:-10]));self.assertTrue(np.all(got[:2]==0))
 def test_gap_fill_requires_agreement_and_both_sides(self):
  x=np.arange(-15.,16.);y=np.arange(-5.,6.);q=np.full((len(y),len(x)),.7);mask=np.ones_like(q,dtype=bool);mask[:,15]=False;mask[:,:3]=False
  z,m=bridge_small_gaps(q,mask,x,y,(np.ones_like(q),np.zeros_like(q)))
  self.assertTrue(m[:,15].all());self.assertTrue(np.allclose(z[:,15],.7));self.assertFalse(m[:,0].any())
if __name__=='__main__':unittest.main()
