"""Assertions for H2a model isolation, shape, and source-only geometry."""
import unittest

import numpy as np
import torch
from torch import nn

from model_spec_dg_router import CrossRoomMixStyle, SpecDGRouter, loss
from train_eval_h2a_loro import LABEL, PERSON, ROOM, ROOMS, batches, geometric_median, prototypes, split


class H2aTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = SpecDGRouter(np.zeros((27,17,3)), np.arange(54).reshape(27,2), 50.)

    def test_no_bn_and_size(self):
        for module in self.model.modules():
            self.assertNotIsInstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
        count = sum(p.numel() for p in self.model.parameters())
        self.assertTrue(300_000 <= count <= 900_000, count)

    def test_mixstyle(self):
        style = CrossRoomMixStyle()
        x = torch.arange(4*3*4*5,dtype=torch.float32).reshape(4,3,4,5)
        rooms = torch.tensor([0,0,1,1])
        self.assertFalse(torch.equal(style.train()(x,rooms),x))
        torch.testing.assert_close(style(x,torch.zeros_like(rooms)),x,atol=0,rtol=0)
        style.eval()
        torch.testing.assert_close(style(x,rooms),style(x,rooms.flip(0)),atol=1e-6,rtol=0)
        torch.testing.assert_close(style(x,rooms),x,atol=0,rtol=0)

    def test_loro_prototypes(self):
        rng=np.random.default_rng(42)
        gt = np.zeros((810,2,17,3))
        gt[:,:,:,0] = LABEL[:,None,None]
        gt[:,:,1,2] = LABEL[:,None]
        for room in ROOMS:
            source,held = split(room)
            self.assertEqual((len(source),len(held)),(540,270))
            self.assertFalse(set(ROOM[source]) & set(ROOM[held]))
            self.assertFalse(set(PERSON[source]) & set(PERSON[held]))
            mask = ((source//27)%10) < 8
            bank = prototypes(gt[source],LABEL[source],mask,geometric_median)
            damaged=gt.copy()
            damaged[held] = rng.normal(size=gt[held].shape)*1e9
            replica = prototypes(damaged[source],LABEL[source],mask,geometric_median)
            for x,y in zip(bank,replica):
                np.testing.assert_array_equal(x,y)
            np.testing.assert_array_equal(bank[0][:,1,2],np.arange(27))

    def test_pair_batched_training_coverage(self):
        source,_ = split('E01')
        labels = LABEL[source]
        room_ids = ROOM[source]
        order = np.concatenate(list(batches(labels,room_ids,32,np.random.default_rng(42))))
        np.testing.assert_array_equal(np.sort(order),np.arange(540))
        np.testing.assert_array_equal(labels[order[::2]],labels[order[1::2]])
        self.assertTrue(np.all(room_ids[order[::2]] != room_ids[order[1::2]]))

    def test_forward_backward_and_eval_determinism(self):
        x = torch.rand(4,5,24,50)
        rooms = torch.tensor([0,1,0,1])
        out = self.model.train()(x,rooms)
        self.assertEqual(out['pred_xyz'].shape,(4,50,17,3))
        self.assertEqual(out['logits'].shape,(4,27))
        self.assertEqual(out['semantic'].shape,(4,128))
        self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))
        torch.testing.assert_close(out['pred_xyz'][:,:,0,0],torch.full((4,50),50.))
        loss(out,torch.tensor([0,0,1,1]),rooms,torch.zeros_like(out['pred_xyz'])).backward()
        for variable in (self.model.classes,self.model.shallow.conv[0].weight):
            self.assertTrue(torch.isfinite(variable.grad).all())
            self.assertGreater(variable.grad.abs().sum().item(),0.)
        self.model.eval()
        with torch.inference_mode():
            torch.testing.assert_close(self.model(x,rooms)['logits'],self.model(x)['logits'],atol=1e-6,rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
