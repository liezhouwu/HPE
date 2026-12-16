"""Controlled short IEEE-FP32 vs TF32 pose fork, scored on full E04 after both arms finish."""
from hashlib import sha256
from itertools import islice
from time import perf_counter
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_official_p3 as runner
from probe_official_pose_trajectory import OUT, RUN, dt, e04_features, group_e04_head_batches, head, load_args, write_score_table
from summarize_pose_attribution import archived_overall


STEPS = 128


def main():
    sys.path.insert(0, str(dt.HERE.parents[1]))
    from evaluate.mmfi_evaluation import evaluate_predictions_mm

    torch.set_num_threads(1)
    args = load_args()
    state = dt.load_checkpoint(RUN / 'checkpoints/seed_42/full/best.pt')
    assert state['phase'] == 'train' and state['epoch'] == 50 and state['recipe']['cuda_matmul_precision'] == 'tf32'
    data = runner.SourceFrames(args.dataset_root, False, use_cache=True)
    rng_generator = torch.Generator().manual_seed(args.init_rand_seed)
    sampler = DataLoader(range(len(data)), batch_size=args.batch_size, shuffle=True, drop_last=True,
                         generator=rng_generator, num_workers=0)
    ids = torch.stack(list(islice(sampler, STEPS)))
    batches = [tuple(t.cuda() for t in torch.utils.data.default_collate([data[i] for i in batch]))
               for batch in ids.tolist()]
    assert ids.shape == (STEPS,32) and len(torch.unique(ids)) == STEPS*32
    order = sha256(ids.numpy().astype('<i8').tobytes()).hexdigest()
    model = dt.pose_model().cuda()
    trainable = {name for name,p in model.named_parameters() if p.requires_grad}
    snapshots, rng, source_errors, elapsed_s = {}, {}, {}, {}
    reference = runner.load_reference('official_utils_tf32_short', 'utils.py')
    torch.backends.cudnn.benchmark = False
    for precision in ('ieee','tf32'):
        torch.backends.cuda.matmul.fp32_precision = precision
        model.load_state_dict(state['state_dict'])
        model.train()
        reference.setup_seed(args.seed)
        opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                              weight_decay=args.pose_weight_decay)
        loss_sum = 0.
        begun = perf_counter()
        for x,y in batches:
            pred,_ = model(x)
            loss = (pred-y).norm(dim=-1).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
            loss_sum += float(loss.detach())
        elapsed_s[precision] = perf_counter()-begun
        source_errors[precision] = 1000*loss_sum/STEPS
        snapshots[precision] = {k:v.cpu() for k,v in model.state_dict().items() if k in trainable}
        rng[precision] = torch.cuda.get_rng_state()
        assert all(torch.isfinite(v).all() for v in snapshots[precision].values())
        print(f'POSE_PRECISION_TRAIN {precision} steps={STEPS} batch_sha256={order} '
              f'train_MPJPE={source_errors[precision]:.6f} elapsed_s={elapsed_s[precision]:.2f}',flush=True)
    assert torch.equal(rng['ieee'],rng['tf32'])
    del model, batches
    base = state['state_dict']
    ieee, tf32 = snapshots.values()
    def l2(first, second):
        return sum((first[k].double() - second[k].double()).square().sum().item() for k in trainable)**0.5
    step_l2 = l2(ieee, base)
    assert step_l2 > 0
    relative_delta = l2(ieee, tf32) / step_l2
    model, feats, _, keys, archive, truth = e04_features(args)
    subjects = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    assert [key[1] for key in keys] == [s for s in subjects for _ in range(27)]
    rows = []
    with torch.inference_mode():
        feats = group_e04_head_batches(model, feats, archive)
        for name, weights in (('archived_start', None), ('ieee', ieee), ('tf32', tf32)):
            if weights is None:
                pred = archive
            else:
                model.load_state_dict(weights,strict=False)
                pred = torch.cat([head(model, f) for f in feats]).cpu().numpy().reshape(truth.shape)
            root = (pred - truth)[:,:,0] * 1000
            mp,pa = evaluate_predictions_mm(pred.reshape(-1,17,3),truth.reshape(-1,17,3))
            rows.append((name,'ALL',80190,mp,pa,float(np.linalg.norm(root,axis=-1).mean()),float(root[:,:,0].mean())))
            joint = np.linalg.norm((pred.astype(np.float64)-truth)*1000,axis=-1).reshape(10,-1)
            for i, who in enumerate(subjects):
                root_part = root[i*27:(i+1)*27]
                rows.append((name,who,8019,float(joint[i].mean()),None,float(np.linalg.norm(root_part,axis=-1).mean()),
                             float(root_part[:,:,0].mean())))
            print(f'POSE_PRECISION_E04 {name} MPJPE={mp:.6f} PA={pa:.6f} mm root={rows[-11][-2]:.3f}',flush=True)
    ref = archived_overall(RUN/'results/full/e04_all_seed_42.npz')
    np.testing.assert_allclose(rows[0][3:5],[float(ref[k]) for k in ('mpjpe','pa_mpjpe')],rtol=0,atol=1e-8)
    path = OUT / 'e04_pose_tf32_short'
    write_score_table(path.with_suffix('.csv'), ('branch','subject','n_frames','mpjpe_mm','pa_mpjpe_mm',
                                                'root_error_mm','root_x_bias_mm'), rows)
    dt.atomic_save(path.with_suffix('.json'), dict(diagnostic_only=True,start_epoch=50,source_updates=STEPS,
                   n_source_frames=STEPS*32,source_batch_sha256=order,dropout_rng_equal=True,
                   source_mpjpe_mm=source_errors,train_elapsed_s=elapsed_s,head_delta_relative_l2=relative_delta))
    print(f'POSE_PRECISION_DELTA head_l2_delta_over_ieee_update_l2={relative_delta:.6f}',flush=True)


if __name__ == '__main__':
    main()
