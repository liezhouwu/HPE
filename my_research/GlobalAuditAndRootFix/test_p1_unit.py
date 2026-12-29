import unittest
from audit_sota_dynamics import dynamic,staticize
from verify_phys_root_router import (KEYS, ROOM, PERSON, ACTION, check_keys, fold, gt, inner_groups,
                                     permutation, prototypes, np, select, sentinel, variance_ratio)


class P1Tests(unittest.TestCase):
    def test_no_e04_guard(self):
        for key in [['E01','S31','A01'],['E04','S01','A01']]:
            with self.assertRaises(AssertionError): check_keys(np.array([key]),KEYS[:1])
    def test_constant_sentinel(self): sentinel(gt())
    def test_dynamic_cosine_and_staticization(self):
        g=np.zeros((1,50,17,3)); p=g.copy(); wave=np.sin(np.arange(50)*2*np.pi/50)
        g[0,:,1,0]=wave; p[0,:,1,1]=4*wave
        a=dynamic(p,g); self.assertAlmostEqual(a['cosine'][0],0.); self.assertGreater(a['variance_ratio'][0],1.)
        def err(p): return np.linalg.norm(p-g,axis=-1).mean()
        self.assertLess(err(staticize(p)),err(p))
    def test_ruleA_variance_ratio(self):
        rows=fold('E03')[1]; ar=(rows%27-13)[:,None]; shift=(ROOM[rows]=='E01')[:,None]
        root=100*shift*np.array([[1,.01,.01]])+ar*np.array([[.01,3,8]])
        ratio=variance_ratio(root,ROOM[rows],PERSON[rows],ACTION[rows])['ratio']
        self.assertEqual((np.array(ratio)<2).tolist(),[True,False,False])
    def test_ruleB_oof_zero_leakage(self):
        y=gt(); f,s,h=fold('E01'); z=np.random.default_rng(42).normal(size=(810,27)); yy=y.copy(); zz=z.copy(); yy[h]+=99999; zz[h]-=100000
        a=inner_groups(y,s,h); b=inner_groups(yy,s,h); locked=[True,False,False]
        self.assertEqual(select(z[s],a,locked),select(zz[s],b,locked))
        for p,q in zip(prototypes(y,f,s),prototypes(yy,f,s)): np.testing.assert_array_equal(p,q)
    def test_perm_hash(self): self.assertEqual(permutation()[1],4923349)

if __name__=='__main__': unittest.main(verbosity=2)

