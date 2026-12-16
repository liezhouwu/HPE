"""Isolate pretraining iterator order at its first point of divergence (epoch 2)."""
from argparse import ArgumentParser
from hashlib import sha256
import msvcrt

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_official_p3 as runner
from probe_pretrain_epoch1_precision import CHECKPOINT, OUT as EPOCH1, load_trial
from probe_source_root import official_encoder_contrast

OUT = EPOCH1.with_name('official_p3_pretrain_sampler_epoch2')
ANCHORS = 810 * 296


def order(generator, batch, exhaust):
    loader = DataLoader(range(ANCHORS), batch_size=batch, shuffle=True, drop_last=True, generator=generator)
    ids = torch.cat(list(runner.training_batches(loader, exhaust=exhaust)))
    assert len(ids) == 936 * 256
    return ids, generator.get_state()


def fingerprint(s):
    return sha256(s.numpy().astype('<i8').tobytes()).hexdigest()


def preflight():
    args, _ = load_trial()
    path = EPOCH1 / CHECKPOINT
    parent = runner.dt.load_checkpoint(path)
    assert (parent['epoch'], parent['micro_steps'], parent['updates'], parent['overflow_skips']) == (1, 936, 58, 0)
    assert parent['pending_gradients'] and parent['grad_scaler']['scale'] > 0
    assert parent['recipe']['workers'] == 0 and 'epoch_iterator' not in parent['recipe']
    torch.manual_seed(args.init_rand_seed)
    runner.dt.pretrain_model(args)  # Consumes the same CPU initialization RNG as fit().
    initial = torch.get_rng_state()
    batch = args.pretrain_micro_batch
    legacy_1, legacy_rng = order(torch.Generator().set_state(initial), batch, False)
    official_1, official_rng = order(torch.Generator().set_state(initial), batch, True)
    assert torch.equal(legacy_1, official_1) and torch.equal(legacy_rng, parent['rng']['torch'])
    trial = torch.Generator().set_state(legacy_rng)
    torch.randperm(ANCHORS, generator=trial)
    assert torch.equal(trial.get_state(), official_rng)
    starts = {'legacy': legacy_rng, 'exhaust': official_rng}
    expected = {k: order(torch.Generator().set_state(v), batch, k == 'exhaust') for k,v in starts.items()}
    same = int((expected['legacy'][0] == expected['exhaust'][0]).sum())
    assert same < 20
    print(f'PRETRAIN_SAMPLER_PREFLIGHT epoch1_order_and_archived_rng=verified epoch2_same_positions={same}/{len(legacy_1)}', flush=True)
    return args, parent, starts, expected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='add exactly one epoch per arm, then score frozen roots')
    cli = parser.parse_args()
    torch.set_num_threads(1)
    args, parent, starts, expected = preflight()
    if not cli.run:
        return
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
    OUT.mkdir(parents=True, exist_ok=True)
    states = {}
    with (OUT / 'run.lock').open('a+b') as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        base = args.official_config.copy()
        for name, start in starts.items():
            args.work = OUT / name
            delta = {'epoch_iterator': 'exhaust'} if name == 'exhaust' else {}
            args.official_config = base | delta
            recipe = parent['recipe'] | delta
            branch = args.work / CHECKPOINT
            if not branch.is_file():
                branch.parent.mkdir(parents=True, exist_ok=True)
                seed = parent | {'recipe': recipe, 'rng':parent['rng'] | {'torch':start}}
                runner.dt.atomic_save(branch, seed, checkpoint=True)
            saved = runner.dt.load_checkpoint(branch)
            if saved['recipe'] != recipe or saved['epoch'] not in (1, 2):
                raise ValueError(f'Existing branch is not compatible: {branch}')
            if saved['epoch'] == 1:
                assert torch.equal(saved['rng']['torch'], start)
            del saved
            state = runner.fit(args, 'pretrain', stop=2)
            assert (state['epoch'], state['micro_steps']) == (2, 1872)
            assert state['updates'] + state['overflow_skips'] == 117
            assert torch.equal(state['rng']['torch'], expected[name][1]), 'Epoch-2 sampler trace mismatch'
            states[name] = state
            print(f'PRETRAIN_SAMPLER_RESULT arm={name} epoch=2 updates={state["updates"]} '
                  f'order={fingerprint(expected[name][0])}', flush=True)
        a,b = states.values()
        np.testing.assert_array_equal(a['rng']['numpy'][1], b['rng']['numpy'][1])
        assert a['rng']['numpy'][0] == b['rng']['numpy'][0] and a['rng']['numpy'][2:] == b['rng']['numpy'][2:]
        assert a['rng']['python'] == b['rng']['python']
        assert all(torch.equal(x,y) for x,y in zip(a['rng']['cuda'], b['rng']['cuda'], strict=True))
        assert a['scheduler'] == b['scheduler']
        runner.dt.atomic_save(OUT/'epoch2_sampler.json', dict(diagnostic_only=True, epoch=2,
            both_start_from=str(EPOCH1/CHECKPOINT), updates={k:v['updates'] for k,v in states.items()},
            epoch2_batch_order_sha256={k:fingerprint(v[0]) for k,v in expected.items()}))
        del a,b,states,parent,state
        official_encoder_contrast(tuple((k, OUT/k/CHECKPOINT, 2) for k in starts),
                                  filename=f'{OUT.name}/root_probe.csv')


if __name__ == '__main__':
    main()
