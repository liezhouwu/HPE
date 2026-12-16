"""Locate epoch-24 absolute-pose change inside the DT-Pose decoder, without retraining."""
from itertools import product
from math import factorial

import numpy as np
import torch

from probe_official_pose_trajectory import OUT, RUN, dt, e04_features, group_e04_head_batches, head, load_args, write_score_table


PARTS = ('last_xyz_bias', 'last_xyz_weight', 'upstream_head')
CHOICES = tuple(product(range(2), repeat=3))


def contributions(metrics):
    total = np.zeros((len(PARTS), *metrics[CHOICES[0]].shape))
    for i in range(len(PARTS)):
        for c in CHOICES:
            if not c[i]:
                flip = tuple(1 if j == i else v for j, v in enumerate(c))
                k = sum(c)
                total[i] += (metrics[c] - metrics[flip]) * factorial(k) * factorial(2-k) / 6
    np.testing.assert_allclose(total.sum(axis=0), metrics[CHOICES[0]] - metrics[CHOICES[-1]], atol=1e-9, rtol=0)
    return total


def main():
    torch.set_num_threads(1)
    alt = OUT.with_name(OUT.name + '_exhaust')
    model, features, _, keys, archive, truth = e04_features(load_args())
    subjects = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    assert [key[1] for key in keys] == [s for s in subjects for _ in range(27)]
    models = ('formal_50', 'exhaust_25', 'exhaust_24')
    trained = {k for k, p in model.named_parameters() if p.requires_grad}
    params = {models[0]: {k:v for k,v in dt.load_checkpoint(RUN / 'checkpoints/seed_42/full/best.pt')['state_dict'].items()
                          if k in trained}}
    for name, epoch in zip(models[1:], (25, 24), strict=True):
        snap = dt.load_checkpoint(alt/f'epoch_{epoch:03}.pt')
        assert snap['epoch'] == epoch
        params[name] = snap['head']
    assert all(set(w) == trained for w in params.values())
    layer = model.fc[2]
    record = []
    archive = archive.reshape(-1,17,3)
    truth = truth.reshape(10,8019,17,3).astype(np.float64)
    with torch.inference_mode():
        features = group_e04_head_batches(model, features, archive)
        # Keep the epoch-24 penultimate states and one comparison checkpoint on GPU.
        def hidden(name):
            model.load_state_dict(params[name], strict=False)
            activations = []
            with layer.register_forward_pre_hook(lambda _m, x: activations.append(x[0])):
                for f in features:
                    head(model, f)
            return torch.cat(activations)

        h24 = hidden(models[2])
        for start in models[:2]:
            h = (hidden(start), h24)
            weights = [params[n]['fc.2.weight'].cuda() for n in (start, models[2])]
            bias = [params[n]['fc.2.bias'].cuda() for n in (start, models[2])]
            # Each linear map is evaluated with both inputs; adding the bias is an exact shared translation.
            xyz = {(w,u): torch.nn.functional.linear(h[u], weights[w]).cpu().numpy().reshape(truth.shape)
                   for w,u in product(range(2), repeat=2)}
            metrics, pred_root = {}, {}
            for c in CHOICES:
                prediction = xyz[c[1],c[2]].astype(np.float64) + bias[c[0]].cpu().numpy()
                if start == models[0] and c == CHOICES[0]:
                    np.testing.assert_allclose(prediction.reshape(archive.shape), archive, atol=5e-6, rtol=0)
                error = np.linalg.norm((prediction - truth) * 1000, axis=-1)
                frame_score = error.mean(axis=(1,2))
                metrics[c] = np.r_[frame_score.mean(), frame_score]
                pred_root[c] = prediction[:, :, 0, 0].mean() * 1000
            effects = contributions(metrics)
            a, b = metrics[CHOICES[0]], metrics[CHOICES[-1]]
            assert np.isclose(b[0],336.03644206,rtol=0,atol=0.0001)
            assert np.isclose(a[0],379.41058639 if start == models[0] else 386.66576041,rtol=0,atol=0.0001)
            delta_bias_mm = (bias[1] - bias[0]).cpu().numpy() * 1000
            print(f'DECODER_SWAP {start}->exhaust_24 xyz_bias_delta_mm={delta_bias_mm.tolist()} '
                  f'root_X_delta_mm={pred_root[CHOICES[-1]]-pred_root[CHOICES[0]]:+.3f} '
                  f'mpjpe={a[0]:.3f}->{b[0]:.3f} gains={dict(zip(PARTS,effects[:,0].round(3)))}', flush=True)
            for i, who in enumerate(('ALL', *subjects)):
                record.append((start, models[2], who, 80190 if i==0 else 8019, a[i], b[i], a[i]-b[i], *effects[:,i]))
            del h, xyz
    write_score_table(alt/'e04_epoch24_decoder_swaps.csv', ('from','to','subject','n_frames','old_mp_mm','new_mp_mm',
                     'gain_mm',*(k+'_gain_mm' for k in PARTS)), record)


if __name__ == '__main__':
    main()
