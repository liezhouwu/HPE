"""Synthetic checks for calibration scope and adaptation isolation."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

import run_probe as p


class ProtocolTests(unittest.TestCase):
    def test_no_calibrator_self_eval(self):
        for room in p.data.ROOMS:
            held = p.data.split_fold(room)['held']
            rounds = p.rotations(held)
            self.assertEqual(len(rounds),10)
            for cal, tests in rounds:
                self.assertNotIn(cal,tests)
                self.assertEqual(len(tests),9)
            for s in held:
                self.assertEqual({cal for cal, tests in rounds if s in tests},set(held)-{s})

    def test_freeze_and_isolation(self):
        torch.manual_seed(42)
        model = p.RoomModel(p.PoseAE(torch.zeros(48)),p.CSIEncoder(),p.RootHead()).eval()
        before = copy.deepcopy(model.state_dict())
        x,y = torch.randn(2,50,171),torch.randn(2,50,51)
        cfg = dict(lr=.003,steps=2,reg=.001)
        zero = p.calibrate_room(model,x,y,dict(cfg,steps=0))
        self.assertTrue(torch.equal(p.predict(model,x),p.predict(zero,x)))
        work = p.calibrate_room(model,x,y,cfg)
        for name, param in work.named_parameters():
            if not name.startswith('adapter.'):
                self.assertIsNone(param.grad)
                self.assertTrue(torch.equal(param,before[name]))
            self.assertFalse(param.requires_grad)
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in work.state_dict().items() if k.startswith('adapter.')))
        fresh = p.calibrate_room(model,-x,y,dict(cfg,steps=0))
        for k,v in fresh.state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
            self.assertTrue(torch.equal(model.state_dict()[k],before[k]))
        self.assertLess(float(p.predict(work,x)[...,48:].mean(1).abs().max()),1e-6)

    def test_select_same_room_pairing(self):
        for room in p.data.ROOMS:
            fold = p.data.split_fold(room)
            pairs = p.select_pairs(fold)
            self.assertEqual(len(pairs),4)
            self.assertEqual({a for a,b in pairs},set(fold['select']))
            for a,b in pairs:
                self.assertNotEqual(a,b)
                self.assertIn((b,a),pairs)
                self.assertEqual(p.PERSON_ROOM[a],p.PERSON_ROOM[b])
                self.assertNotEqual(p.PERSON_ROOM[a],room)
                self.assertTrue({a,b}.isdisjoint(fold['held']))
            with self.assertRaises(ValueError):
                p.select_pairs(dict(fold,select=fold['select'][:3]+fold['held'][:1]))

    def test_fit_only_top3_actions(self):
        fold = p.data.split_fold('E03')
        fit = np.flatnonzero(np.isin(p.PERSON,fold['fit']))
        y = np.zeros((810,50,51),np.float32)
        for i,a in enumerate(p.data.ACTIONS,1):
            y[p.ACTION == a,0,0] = 10000 if a in p.data.STATIC else i
        top,scores = p.top3_actions(y[fit],p.ACTION[fit])
        y[np.setdiff1d(np.arange(810),fit)] = 1e9
        self.assertEqual(p.top3_actions(y[fit],p.ACTION[fit]),(top,scores))
        self.assertEqual(top,['A27','A26','A25'])
        self.assertEqual(len(scores),18)
        self.assertTrue(set(top).isdisjoint(p.data.STATIC))

    def test_e04_guard(self):
        with patch.object(p.tta,'read_record') as read, patch.object(p.np,'load') as load:
            for key in [('E04','S01','A01'),('E04','S31','A01'),
                        *((r,f'S{i}','A01') for r in p.data.ROOMS for i in range(31,41))]:
                with self.assertRaises(ValueError):
                    p.read_record(key)
            read.assert_not_called()
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
