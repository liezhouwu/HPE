import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aggregate_baselines import assemble_model, compare, OURS, BASE
from loro_splits import (KEY_ARRAY,ROOMS,fold_indices,guard_path,validate_key,save_fold_prediction,load_prediction)
from wifi_frames import normalize_frames


class BenchmarkTests(unittest.TestCase):
    def test_splits_match_frozen_historical_protocol(self):
        import run_frozen
        self.assertTrue(np.array_equal(run_frozen.KEYS,KEY_ARRAY))
        for room in ROOMS:
            fold=fold_indices(room)
            for part,people in run_frozen.audit.shared.split_fold(room).items():
                expected=np.flatnonzero(np.isin(KEY_ARRAY[:,1],people))
                np.testing.assert_array_equal(fold[part],expected)
            self.assertEqual(len(np.intersect1d(fold['source'],fold['held'])),0)

    def test_guard(self):
        for p in ('x/E04/a','x/S31/a','x/S40/a','x/ENV_LAG4/a','x/csi_cache/a'):
            with self.subTest(p=p), self.assertRaises(ValueError): guard_path(p)
        for key in (('E01','S31','A01'),('E03','S11','A01'),('E01','S01','A28'),('E04','S40','A01')):
            with self.assertRaises(ValueError): validate_key(key)

    def test_archive_and_fit_only_constant_root(self):
        gt=np.zeros((810,50,17,3)); records={}
        for i,r in enumerate(ROOMS): gt[fold_indices(r)['held']]=i+1
        with tempfile.TemporaryDirectory() as d:
            for r in ROOMS:
                path=Path(d)/f'{r}.npz'; ids=fold_indices(r)['held']; pred=np.zeros((270,50,17,3))
                save_fold_prediction(path,pred,KEY_ARRAY[ids],'rel_plus_const_root','A_fit_select',1,10.)
                records[r]=load_prediction(path,r)
                with self.assertRaises(ValueError):
                    save_fold_prediction(path,pred,KEY_ARRAY[ids][::-1],'rel_plus_const_root','A_fit_select',1,10.)
            pred,_=assemble_model(records,gt)
            for r,want in zip(ROOMS,(2.5,2.,1.5)):
                np.testing.assert_allclose(pred[fold_indices(r)['held']],want)
            gt[fold_indices('E01')['held']]+=999.
            mutated,_=assemble_model(records,gt)
            np.testing.assert_array_equal(mutated[fold_indices('E01')['held']],pred[fold_indices('E01')['held']])

    def test_frame_local_normalization(self):
        data=np.random.default_rng(5).normal(size=(2,3,114,10)).astype('f')
        data[0,0,1,2]=np.nan
        isolated=normalize_frames(data[:1]); data[1]*=500
        np.testing.assert_array_equal(isolated,normalize_frames(data)[:1]); self.assertTrue(np.isfinite(isolated).all())

    def test_aggregate_joint_holm(self):
        gt=np.broadcast_to(np.random.default_rng(3).normal(size=(1,50,17,3)),(810,50,17,3))
        scores,tests=compare({OURS:gt,BASE:gt+1,'sample':gt+2},gt)
        self.assertEqual(scores[OURS]['overall']['abs_mpjpe_mm'],0.)
        self.assertAlmostEqual(scores['sample']['overall']['abs_mpjpe_mm'],np.sqrt(12.))
        self.assertEqual(len(tests),8)
        for t in tests:
            self.assertEqual(t['subjects'],30); self.assertGreaterEqual(t['p_holm'],t['p'])
        minimum=min(tests,key=lambda t:t['p'])
        self.assertAlmostEqual(minimum['p_holm'],minimum['p']*8)

if __name__=='__main__': unittest.main(verbosity=2)
