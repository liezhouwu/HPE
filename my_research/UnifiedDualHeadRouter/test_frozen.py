import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eval_harness as h
import run_frozen as r
from BaselineLOROBenchmark.loro_splits import fold_indices, guard_path


class FrozenTests(unittest.TestCase):
    def test_guard_and_shapes(self):
        for path in ('E04/x','E01/S31/A01','env_lag4/x','csi_cache/x'):
            with self.assertRaises(ValueError): guard_path(path)
        for room in r.ROOMS:
            f=fold_indices(room)
            self.assertEqual([len(f[k]) for k in ('fit','select','source','held')],[432,108,540,270])
            self.assertEqual(len(np.intersect1d(f['source'],f['held'])),0)

    def test_temperature(self):
        z=np.array([[0.,1.,-1.]+[0.]*24]); c=np.array([1.,2.,3.]); d=np.zeros((27,3)); d[:3]=np.eye(3)
        self.assertGreater(np.max(np.abs(r.entropy_conf(z,1.)[0]-r.entropy_conf(z,.5)[0])),1e-6)
        a=r.route_from_params(z,[0],c,d,1.,1.)
        self.assertGreater(np.linalg.norm(a-r.route_from_params(z,[0],c,d,.5,1.)),1e-6)
        np.testing.assert_array_equal(r.route_from_params(z,[0],c,d,np.inf,1.),c[None])

    def test_eval_invariance(self):
        rng=np.random.default_rng(1); p=rng.normal(size=(3,50,17,3)); g=rng.normal(size=p.shape)
        abc=h.metric_arrays(p,g)
        rotation=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        xyz=h.metric_arrays(p@rotation+9,g@rotation+9)
        for metric in h.ENDPOINTS: np.testing.assert_allclose(abc[metric],xyz[metric],atol=1e-6,rtol=0)
        zeros=h.metric_arrays(g,g)
        self.assertLess(zeros['pa_mpjpe_mm'].max(),1e-6)
        np.testing.assert_array_equal(zeros['root_mse_xyz_mm2'],0.)
        y=np.zeros((1,50,17,3)); x=y.copy(); x[:,:,1,0]=17
        np.testing.assert_array_equal(h.metric_arrays(x,y)['rel_mpjpe_mm'],[1.])

    def test_no_held_leakage(self):
        rng=np.random.default_rng(2); roots=rng.normal(size=(810,50,3)); logits=rng.normal(size=(810,27))
        f=fold_indices('E01'); fit,source,held=[f[k] for k in ('fit','source','held')]
        chosen=r.select_root(roots,logits,source,held,fit); proto=r.root_prototypes(roots,fit,source)
        roots[held]=999.; logits[held]=-321
        self.assertEqual(chosen,r.select_root(roots,logits,source,held,fit))
        self.assertEqual(chosen,r.select_root(roots,logits[source],source,held,fit))
        for a,b in zip(proto,r.root_prototypes(roots,fit,source)): np.testing.assert_array_equal(a,b)
        fit_score={'inner_loro_axis_T1_root_err_mm':100.,'inner_loro_axis_Tgrid_root_err_mm':99.}
        alt=dict(fit_score,inner_loro_axis_Tgrid_root_err_mm=100.8)
        self.assertEqual(r.frozen_variant({'E01':fit_score,'E02':alt}),'axis_T1')
        self.assertEqual(r.frozen_variant({'E01':fit_score,'E02':fit_score}),'axis_Tgrid')
        z1=np.zeros((len(held),27)); z2=z1.copy(); z2[:,0]=10
        p1=r.route_from_params(z1,held,*proto,1.,1.)
        p2=r.route_from_params(z2,held,*proto,1.,1.)
        self.assertGreater(np.linalg.norm(p1-p2),0.)

    def test_sentinel_rejects_mismatch(self):
        names=('const_root_const_rel','const_root_fused_rel','oracle_action27_both')
        values=((115.357,102.716),(112.616,98.457),(81.095,65.590))
        scores={k:{'overall':dict(zip(h.ENDPOINTS[2:],v))} for k,v in zip(names,values)}
        self.assertEqual(len(r.verify_sentinels(scores)),6)
        scores[names[0]]['overall']['rel_mpjpe_mm']+=.06
        with self.assertRaises(ArithmeticError): r.verify_sentinels(scores)

if __name__=='__main__': unittest.main(verbosity=2)
