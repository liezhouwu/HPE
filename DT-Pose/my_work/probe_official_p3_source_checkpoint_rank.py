"""Does source-only ranking find the low E04 error checkpoint in the frozen-encoder replay?"""
from argparse import ArgumentParser
import csv

import numpy as np
import torch

import run_official_p3 as runner
from probe_official_pose_trajectory import OUT, RUN, dt, head, load_args, write_score_table


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--through', type=int, choices=(25, 50), default=25)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    cli = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    args = load_args()
    source = runner.SourceFrames(args.dataset_root, pairs=False, use_cache=True)
    assert len(source.paths) == 810 and len(source) == 239760 and runner.ANCHORS == 296
    assert [p.parts[-3] for p in source.paths] == [f'E0{e}' for e in (1, 2, 3) for _ in range(270)]
    model = dt.pose_model().to(cli.device).eval()
    best = dt.load_checkpoint(RUN / 'checkpoints/seed_42/full/best.pt')
    assert best['epoch'] == 50
    model.load_state_dict(best['state_dict'])
    del best
    # Frame 297 is never the supervised anchor in the official frame-mode training loader.
    x = np.stack([dt.csi_frames(p)[296] for p in source.cached_paths])
    y = np.stack([dt.labels(p / 'ground_truth.npy')[296] for p in source.paths]).astype(np.float64)
    assert x.shape == (810, 3, 114, 10) and y.shape == (810, 17, 3)
    alt = OUT.with_name(OUT.name + '_exhaust')
    output = alt / f'source_frame297_rank_first{cli.through}'
    rows = []
    with torch.inference_mode():
        features = [model(t.to(cli.device))[1] for t in torch.from_numpy(x).split(args.batch_size)]
        for epoch in range(1, cli.through + 1):
            ckpt = dt.load_checkpoint(alt / f'epoch_{epoch:03}.pt')
            assert ckpt['epoch'] == epoch
            model.load_state_dict(ckpt['head'], strict=False)
            pred = torch.cat([head(model, z) for z in features]).cpu().numpy()
            errors = np.linalg.norm((pred - y) * 1000, axis=-1).reshape(3, 270, 17)
            assert np.isfinite(errors).all()
            room_mpjpe = errors.mean(axis=(1, 2))
            rows.append((epoch, errors.mean(), room_mpjpe.max(), errors[..., 0].mean(), *room_mpjpe))
    fields = ('epoch', 'source_mean_mpjpe_mm', 'source_worst_room_mpjpe_mm', 'source_root_error_mm',
              'E01_mpjpe_mm', 'E02_mpjpe_mm', 'E03_mpjpe_mm')
    choices = {criterion: min(rows, key=lambda r: (r[i], r[0]))[0]
               for i, criterion in enumerate(fields[1:4], 1)}
    if cli.through == 50:
        # Confirm CPU and GPU inference implement the same source ranking measurement.
        with (alt / 'source_frame297_rank_first25.csv').open(encoding='utf-8-sig', newline='') as f:
            earlier = list(csv.DictReader(f))
        assert len(earlier) == 25
        for r, previous in zip(rows[:25], earlier, strict=True):
            assert r[0] == int(previous['epoch'])
            np.testing.assert_allclose(r[1:], [float(previous[k]) for k in fields[1:]], atol=0.01, rtol=0)
    write_score_table(output.with_suffix('.csv'), fields, rows)
    print(f'SOURCE_SELECTION choices={choices}', flush=True)
    # Read already scored E04 results only after source-only rules are applied.
    target = 'e04_diagnostic.csv' if cli.through == 50 else 'e04_preview_first25.csv'
    with (alt / target).open(encoding='utf-8-sig', newline='') as f:
        e04 = {int(r['epoch']): float(r['mpjpe_mm']) for r in csv.DictReader(f)}
    assert set(e04) == {r[0] for r in rows}
    e04_min = min(e04, key=lambda e: (e04[e], e))
    scores = {criterion: dict(epoch=e, source_score_mm=float(rows[e-1][fields.index(criterion)]),
                              e04_mpjpe_mm=e04[e], e04_excess_vs_hindsight_mm=e04[e]-e04[e04_min])
              for criterion, e in choices.items()}
    source_ranks_of_best_e04 = {k: next(i for i, r in enumerate(sorted(rows, key=lambda r: (r[j], r[0])), 1)
                                      if r[0] == e04_min) for j, k in enumerate(fields[1:4], 1)}
    dt.atomic_save(output.with_suffix('.json'), dict(diagnostic_only=True, source_frame=297,
                   e04_best_source_metrics_mm=dict(zip(fields[1:], map(float, rows[e04_min-1][1:]))),
                   source_recordings=810, source_shared_recordings_with_training=True, e04_frames=80190,
                   e04_best_epoch=e04_min, e04_best_mpjpe_mm=e04[e04_min],
                   source_ranks_of_best_e04=source_ranks_of_best_e04, scores=scores))
    print(f'SOURCE_SELECTION_CONTRAST scores={scores} best_target_source_rank={source_ranks_of_best_e04}', flush=True)


if __name__ == '__main__':
    main()
