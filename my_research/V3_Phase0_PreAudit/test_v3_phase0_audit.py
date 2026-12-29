"""Synthetic tests, before any dataset access."""
import sys
import unittest
from audit_common import launch

if __name__=='__main__' and len(sys.argv)==1:
    raise SystemExit(launch([('test_v3_phase0_audit.py','--worker')]))

import numpy as np
from run_part1_support_audit import clamp
from run_part2_phase_clean_probe import clean_phase, descriptors, outer_splits, SOURCE, keys_for


class Phase0(unittest.TestCase):
    def test_linear_phase_recovery_after_wrap(self):
        rng = np.random.default_rng(42)
        k = np.linspace(-1.,1.,114)
        phi = .8*np.cos(5*k)+.15*np.sin(8*k)
        expected = phi-phi.mean()-(phi@k)/(k@k)*k
        a = np.r_[-50.,50.,rng.uniform(-50.,50.,100)][:,None]
        b = rng.uniform(-np.pi,np.pi,(len(a),1))
        observed = np.angle(np.exp(1j*(phi+a*k+b)))
        np.testing.assert_allclose(clean_phase(observed),np.broadcast_to(expected,observed.shape),atol=1e-6,rtol=0)

    def test_axis_aligned_box_projection(self):
        x = np.array([[0.,1.,2.],[6.,-1.,2.]])
        got = clamp(x,[0,0,0],[3,3,3]); np.testing.assert_array_equal(got[0],x[0])
        self.assertAlmostEqual(np.linalg.norm(got[1]-x[1]),np.sqrt(10))

    def test_rooms_and_subjects_never_shared_in_loro(self):
        rooms,subjects,_ = np.asarray(keys_for(SOURCE)).T
        for _,tr,va in outer_splits(rooms,subjects)['loro']:
            self.assertFalse(set(rooms[tr])&set(rooms[va])); self.assertFalse(set(subjects[tr])&set(subjects[va]))
            self.assertEqual((len(tr),len(va)),(540,270))

    def test_frame_descriptors_have_comparable_dimensions_and_mask_invalid(self):
        a = np.ones((3,114,10)); p = np.zeros_like(a)
        a[0,0,0]=np.nan; p[0,0,0]=np.inf
        f,bad = descriptors(a,p)
        self.assertEqual(bad,[1,1]); self.assertEqual([len(x) for x in f],[96,90,90,93])
        self.assertTrue(all(np.isfinite(x).all() for x in f))


if __name__=='__main__':
    if sys.argv[1:]!=['--worker']: raise SystemExit('Invoke without arguments.')
    unittest.main(argv=[sys.argv[0]],verbosity=2)
