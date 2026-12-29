"""Read-only frozen-prediction reconstruction and room-anchor ablation."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/FewShotRoomAnchorCalib')
GEMINI = OUT.parent
DATA = Path('D:/OUC/summer_vocation/dataset/my_dataset')
ROOMS = ('E01', 'E02', 'E03')
SEED, DRAWS, LIMIT = 42, 10_000, 480


def launch():
    started = time.monotonic()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    stages = [('synthetic tests', [str(OUT / 'test_room_anchor_calib.py')]),
              ('reconstruction and ablation', [str(Path(__file__).resolve()), '--worker', str(started)])]
    for stage, args in stages:
        remaining = LIMIT - (time.monotonic() - started)
        print(f'{stage}: {remaining:.1f}s remaining in the shared 480s CPU budget', flush=True)
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, LIMIT)
            result = subprocess.run([sys.executable, '-B', '-u', *args], env=env, timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f'Timeout during {stage}; no completed-run verdict.', file=sys.stderr)
            return 124
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch())

import numpy as np

ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
KEYS = np.array([(r, f'S{s:02d}', a) for i, r in enumerate(ROOMS)
                 for s in range(10*i+1, 10*i+11) for a in ACTIONS])
ROOM, PERSON, ACTION = KEYS.T
FRAMES = np.linspace(10, 285, 50, dtype=int)
MODELS = ('ours_v2', 'const_sentinel')
FOUR = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')
AXES = tuple(f'root_rmse_{a}_mm' for a in 'xyz')
FIELDS = FOUR + AXES
EFFECT = (FOUR[0], FOUR[1], *AXES)
STRATEGIES = ('A1', 'A2')
LEVELS = ('1_subject', '1_clip')
SELECTION_RULE = 'Lowest equally weighted mean Abs MPJPE across 1-Subject and 1-Clip; tie within 1e-9 mm favors A1.'
REFS = dict(zip(MODELS, ((223.848, 180.933, 112.111, 97.943), (227.957, 183.267, 115.357, 102.716))))
V3 = 'V3_ruleA_l2_reuseTrel'
ARM = 'geo_proto_e2e'
GEO = GEMINI / 'GeoProtoFreqTime'
CONST = GEMINI / 'UnifiedDualHeadRouter' / 'ours_E01_E03_pred.npz'
HARNESS = CONST.with_name('eval_harness.py')
TF = GEMINI / 'GlobalRootAudit' / 'step18b_logits_E01_E03.npz'
STEP20 = GEO / 'step20c2_E01_E03.json'
LEDGER = GEMINI / 'GlobalAuditAndRootFix' / 'outputs' / 'phys_root_router_results.json'


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def safe(path):
    # Paths are built from fixed names and allowlisted recording IDs; disallow redirected files.
    p = path.resolve(strict=True)
    require(p == path and p.is_file(), f'Unexpected resolved input: {path} -> {p}')
    return p


def check_array(x, shape, path):
    require(x.shape == shape and x.dtype.kind == 'f' and np.isfinite(x).all(),
            f'{path}: expected finite float array {shape}; got {x.shape} {x.dtype}')
    return x


def history_eval():
    spec = importlib.util.spec_from_file_location('frozen_anchor_eval', safe(HARNESS))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def median_root(x):
    # Same Weiszfeld iterations and tolerance as GeoProtoFreqTime/losses.py.
    y = x.mean(0)
    for _ in range(100):
        weights = 1. / np.maximum(np.linalg.norm(x-y, axis=1), 1e-12)
        z = (x * weights[:, None]).sum(0) / weights.sum()
        if np.linalg.norm(z-y) < 1e-7:
            return z
        y = z
    return y


def root_prototypes(gt_source, fit_mask, people, actions):
    r = gt_source[:, :, 0].mean(1)
    centered = np.empty_like(r)
    for s in np.unique(people):
        m = people == s
        centered[m] = r[m] - r[m].mean(0)
    return median_root(r[fit_mask]), np.stack([median_root(centered[fit_mask & (actions == a)]) for a in ACTIONS])


def route_root(fused, base, bank, axis):
    from scipy.special import softmax
    root = []
    require(len(axis) == 3, 'Expected V3 X/Y/Z axis config')
    for i, p in enumerate(axis):
        t, gamma = float(p['T']), float(p['gamma'])
        require(t > 0 and 0 <= gamma <= 1, f'Invalid root route settings: {p}')
        q = softmax(fused / t, axis=1)
        w = np.clip(1+(q*np.log(q+1e-12)).sum(1)/np.log(27), 0, 1)
        w[np.ptp(q, axis=1) == 0] = 0
        root.append((base + gamma*w[:, None]*np.einsum('na,ad->nd', q, bank))[:, i])
    return np.column_stack(root)


def read_json(path):
    return json.loads(safe(path).read_text(encoding='utf-8'))


def reconstruction():
    # Only raw E01–E03 GT; no CSI reads. No training or tuning.
    gt = np.empty((810, 50, 17, 3), dtype=np.float64)
    for i, key in enumerate(KEYS):
        path = DATA.joinpath(*key, 'ground_truth.npy')
        x = np.load(safe(path), allow_pickle=False)
        gt[i] = check_array(x, (297, 17, 3), path)[FRAMES].astype(float) * 1000.
    step = read_json(STEP20)
    protocol = step['protocol']
    require(protocol['version'] == 'step20c2-v1' and not protocol['smoke'] and tuple(protocol['rooms']) == ROOMS, STEP20)
    np.testing.assert_array_equal(protocol['target_frames'], FRAMES, err_msg=str(STEP20))
    v3 = read_json(LEDGER)['models'][ARM][V3]
    with np.load(safe(CONST), allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'], KEYS, err_msg=str(CONST))
        require(z['version'].item() == 'frozen-dual-head-v1', CONST)
        const = check_array(z['const_pred_abs'], gt.shape, CONST).astype(float)
    ours = np.empty_like(gt)
    inputs = [str(p) for p in (CONST, TF, STEP20, LEDGER, HARNESS)]
    with np.load(safe(TF), allow_pickle=False) as tf:
        np.testing.assert_array_equal(tf['keys'], KEYS, err_msg=str(TF))
        require(tf['version'].item() == 'global-root-v2', TF)
        meta = json.loads(tf['meta'].item())
        for room in ROOMS:
            source, held = np.flatnonzero(ROOM != room), np.flatnonzero(ROOM == room)
            fit_mask = ((source // 27) % 10) < 8
            for name, ids in [('source', source), ('held', held), ('fit', source[fit_mask])]:
                np.testing.assert_array_equal(meta[room][name], ids, err_msg=f'{TF} {room}/{name}')
            base, bank = root_prototypes(gt[source], fit_mask, PERSON[source], ACTION[source])
            np.testing.assert_allclose(const[held, :, 0], np.broadcast_to(base, (270,50,3)),
                                       atol=2e-4, rtol=0, err_msg=f'{CONST} {room}: source root mismatch')
            paths = [GEO/'predictions'/f'{ARM}_{room}{s}.npz' for s in ('', '_routed')]
            inputs.extend(map(str, paths))
            for path in paths:
                with np.load(safe(path), allow_pickle=False) as z:
                    require((z['version'].item(), z['arm'].item(), z['room'].item(), z['epochs'].item(), z['smoke'].item())
                            == ('step20c2-v1', ARM, room, 80, False), path)
                    np.testing.assert_array_equal(z['held_keys'], KEYS[held], err_msg=str(path))
                    np.testing.assert_array_equal(z['target_frames'], FRAMES, err_msg=str(path))
                    if path == paths[0]:
                        np.testing.assert_array_equal(z['source_keys'], KEYS[source], err_msg=str(path))
                        np.testing.assert_array_equal(z['seeds'], (42,43,44), err_msg=str(path))
                        members = check_array(z['held_cnn_members'], (3,270,27), path)
                        cnn = check_array(z['held_cnn_mean'], (270,27), path)
                        np.testing.assert_array_equal(members.mean(0), cnn, err_msg=str(path))
                    else:
                        cached = check_array(z['ours'], (270,50,17,3), path).astype(float)
            tf_key = f'held_tf_{room}'
            packed_tf = tf[tf_key]
            require(packed_tf.shape == (810,27), f'{TF}/{tf_key}: unexpected packed shape {packed_tf.shape}')
            # Non-held rows are padded in this historical cache; validate precisely the held slice.
            tf_raw = check_array(packed_tf[held], (270,27), f'{TF}/{tf_key}[held]') * meta[room]['params']['tf105']['T']
            cfg = step['primary'][ARM]['folds'][room]['calibration']
            alpha = cfg['fusion']['alpha']
            fused = alpha*cnn/cfg['cnn']['T'] + (1-alpha)*tf_raw/cfg['tf']['T']
            old_axis = [dict(T=p['T'], gamma=p['gamma0']) for p in cfg['fusion']['axis_Tgrid']]
            old_root = route_root(fused, base, bank, old_axis)
            np.testing.assert_allclose(cached[:,:,0], np.broadcast_to(old_root[:,None,:], (270,50,3)),
                                       atol=1e-5, rtol=0, err_msg=f'{paths[1]} legacy root consistency')
            new_root = route_root(fused, base, bank, v3['calibration'][room]['axis'])
            ours[held] = (cached - cached[:, :, :1]) + new_root[:, None, None, :]
    return gt, dict(zip(MODELS, (ours, const))), v3, inputs


def metrics_dict(x):
    return {**dict(zip(FOUR, map(float, x[:4]))), 'root_rmse_xyz_mm': x[4:].tolist()}


def check_zero(eval_, gt, predictions, v3):
    metrics, validation = {}, {}
    for model, pred in predictions.items():
        raw = eval_.metric_arrays(pred, gt)
        metrics[model] = raw
        got = np.array([raw[k].mean() for k in FOUR])
        err = got - REFS[model]
        require((np.abs(err) < .05).all(), f'Zero-Shot failed for {model}: observed={got}, delta={err}; inputs: {CONST}, {GEO}, {TF}, {LEDGER}')
        validation[model] = dict(reference_mm=list(REFS[model]), observed_mm=got.tolist(),
                                 observed_minus_reference_mm=err.tolist(), passed=True)
        print(f'{model} Zero-Shot PASS: {got.round(6)}; signed delta {err.round(6)}', flush=True)
    for room in ('overall', *ROOMS):
        raw = metrics['ours_v2']; mask = np.ones(len(gt),bool) if room == 'overall' else ROOM == room
        expected = v3['scores'][room]
        actual = [raw[k][mask].mean() for k in FOUR]
        np.testing.assert_allclose(actual, [expected[k] for k in FOUR], atol=1e-5, rtol=0, err_msg=f'V3 ledger {room}')
        np.testing.assert_allclose(np.sqrt(raw['root_mse_xyz_mm2'][mask].mean(0)), expected['root_rmse_xyz_mm'],
                                   atol=1e-5, rtol=0, err_msg=f'V3 ledger XYZ {room}')
    return metrics, validation


def shift(delta, strategy):
    require(strategy in STRATEGIES, f'Unknown strategy: {strategy}')
    return np.asarray(delta, dtype=float) * (np.array([1.,0.,0.]) if strategy == 'A1' else 1.)


def eligible(anchors, people):
    return np.asarray(anchors)[:, None] != np.asarray(people)[None, :]


def anchors_from_error(error):
    # Signed error = prediction - GT. Layout: [subjects, clips, frames, joints, 3].
    by_clip = -error[:, :, :, 0].mean(2)
    return {'1_subject': by_clip.mean(1), '1_clip': by_clip.reshape(-1,3)}


def trial_errors(error, offsets, rel_pa):
    """One test subject, one row per anchor. Quadratic distance with bounded batches."""
    abs_flat = error.reshape(-1, 3)
    root_flat = error[:, :, 0, :].reshape(-1, 3)
    abs2 = np.einsum('nd,nd->n', abs_flat, abs_flat)
    root2 = np.einsum('nd,nd->n', root_flat, root_flat)
    per_trial = np.empty((len(offsets), len(FIELDS)))
    for i in range(0, len(offsets), 16):
        d = offsets[i:i+16]
        block = per_trial[i:i+16]
        d2 = (d*d).sum(1)[:, None]
        for j, (pts, pts2) in enumerate(((abs_flat, abs2), (root_flat, root2))):
            tmp = (2*d) @ pts.T
            tmp += pts2
            tmp += d2
            np.maximum(tmp, 0., out=tmp)
            block[:, j] = np.sqrt(tmp, out=tmp).mean(1)
        block[:, 2:4] = rel_pa
        block[:, 4:] = np.sqrt(np.square(root_flat[None, :, :] + d[:, None, :]).mean(1))
    return per_trial


def no_calibration(raw):
    # Balanced subjects: averaging Abs/Root/Rel/PA matches the historical ledger.
    per_room = {}
    for room in ROOMS:
        people = np.unique(PERSON[ROOM == room])
        cube = np.empty((1, len(people), len(FIELDS)))
        for idx, person in enumerate(people):
            m = PERSON == person
            cube[0, idx] = [*[raw[k][m].mean() for k in FOUR], *np.sqrt(raw['root_mse_xyz_mm2'][m].mean(0))]
        per_room[room] = (people, cube, [], None)
    return per_room


def room_trials(error, raw, nroom, delta, strategy, anchor_ids, cross_room=False):
    mask = ROOM == nroom
    people = np.unique(PERSON[mask])
    e = error[mask].reshape(10,27,50,17,3)
    offsets = shift(delta, strategy)
    owners = np.asarray([x[0] for x in anchor_ids])
    keep = np.ones((len(offsets), len(people)), bool) if cross_room else eligible(owners, people)
    require(np.all(keep.sum(1) == (10 if cross_room else 9)), f'{nroom}: invalid trial eligibility')
    expected_count = len(offsets) if cross_room else len(offsets)*9//10
    require(np.all(keep.sum(0) == expected_count), f'{nroom}: incomplete trials for test subjects')
    cube = np.full((len(delta),len(people),len(FIELDS)), np.nan)
    for j, person in enumerate(people):
        rel_pa = [raw[k][PERSON == person].mean() for k in FOUR[2:]]
        cube[keep[:, j], j] = trial_errors(e[j], offsets[keep[:, j]], rel_pa)
    return people, cube, anchor_ids, offsets


def summarize_trials(byroom):
    rooms, subjects, all_cubes, room_variances = {}, {}, [], []
    for room, (people, cube, ids, offsets) in byroom.items():
        all_cubes.append(cube.reshape(-1,len(FIELDS)))
        mean_subject = np.nanmean(cube, axis=0)
        std_subject = np.nanstd(cube, axis=0)
        per_anchor = np.nanmean(cube, axis=1)
        anchor_sd = per_anchor.std(axis=0)
        room_variances.append(anchor_sd**2)
        by_subject = {}
        for j, person in enumerate(people):
            by_subject[str(person)] = {'mean': metrics_dict(mean_subject[j]), 'sd_across_anchors': metrics_dict(std_subject[j]),
                                       'n_eligible_anchors': int(np.isfinite(cube[:,j,0]).sum()), 'room': room}
        subjects.update(by_subject)
        rooms[room] = {'mean': metrics_dict(mean_subject.mean(0)),
                       'pooled_root_rmse_xyz_mm': np.sqrt(np.nanmean(cube[...,4:]**2, axis=(0,1))).tolist(),
                       'sd_across_room_anchor_trials': metrics_dict(anchor_sd),
                       'anchor_trials': [{'anchor_subject': s, 'anchor_action': a, 'applied_offset_xyz_mm': off.tolist(),
                                          'n_test_subjects': int(np.isfinite(row[:,0]).sum()), 'mean': metrics_dict(m)}
                                         for (s,a),off,row,m in zip(ids, () if offsets is None else offsets,cube,per_anchor)]}
    packed = np.concatenate(all_cubes, axis=0)
    return {'overall': metrics_dict(np.nanmean(packed, axis=0)),
            'overall_pooled_root_rmse_xyz_mm': np.sqrt(np.nanmean(packed[:,4:]**2, axis=0)).tolist(),
            'overall_sd_if_independent_room_anchor_draws': metrics_dict(np.sqrt(np.sum(room_variances,axis=0))/len(rooms)),
            'by_room': rooms, 'by_subject': subjects}


def all_trials(predictions, gt, uncalibrated):
    zeros = {m: summarize_trials(no_calibration(raw)) for m, raw in uncalibrated.items()}
    outcomes = {lev: {} for lev in LEVELS}
    wrong = {}
    for model, pred in predictions.items():
        error = pred - gt
        raw = uncalibrated[model]
        trials = {lev: {a: {} for a in STRATEGIES} for lev in LEVELS}
        bias, ids = {}, {}
        for room in ROOMS:
            room_keys = KEYS[ROOM == room]
            people = np.unique(room_keys[:,1])
            ids[room] = {'1_subject': [(s,None) for s in people], '1_clip': [tuple(row[1:]) for row in room_keys]}
            bias[room] = anchors_from_error(error[ROOM == room].reshape(10,27,50,17,3))
            for lev in LEVELS:
                for a in STRATEGIES:
                    trials[lev][a][room] = room_trials(error,raw,room,bias[room][lev],a,ids[room][lev])
            print(f'{model} {room}: 10 subject-anchor and 270 clip-anchor trials per strategy', flush=True)
        for lev in LEVELS:
            outcomes[lev][model] = {a:summarize_trials(rooms) for a,rooms in trials[lev].items()}
        if model == 'ours_v2':
            source_rooms = dict(zip(ROOMS, ('E03','E01','E02')))
            wrong = {a: summarize_trials({dst:room_trials(error,raw,dst,bias[src]['1_subject'],a,ids[src]['1_subject'],True)
                                          for dst,src in source_rooms.items()}) for a in STRATEGIES}
    return zeros, outcomes, wrong


def field(m, k):
    return m['root_rmse_xyz_mm'][AXES.index(k)] if k in AXES else m[k]


def holm(p):
    p = np.array(p)
    idx = np.argsort(p, kind='stable')
    adj = np.empty_like(p)
    adj[idx] = np.minimum(1., np.maximum.accumulate(np.arange(len(p),0,-1)*p[idx]))
    return adj


def tests(contrasts, signs):
    rows = []
    for label, left, right, endpoints in contrasts:
        people = sorted(left['by_subject'])
        require(people == sorted(right['by_subject']) and len(people) == 30, f'{label}: bad subject alignment')
        for key in endpoints:
            d = np.array([field(left['by_subject'][s]['mean'],key)-field(right['by_subject'][s]['mean'],key) for s in people])
            delta = float(d.mean())
            null = signs @ d / len(d)
            p = (1+np.count_nonzero(np.abs(null) >= abs(delta)-1e-12))/(len(null)+1)
            rows.append(dict(contrast=label, metric=key, mean_left_minus_right_mm=delta, p=float(p), n=len(d)))
    for row, p in zip(rows, holm([t['p'] for t in rows])):
        row['p_holm'] = float(p)
    return rows


def analysis_results(zeros, outcomes, wrong):
    ours, const = MODELS
    selection = {a:float(np.mean([outcomes[lev][ours][a]['overall'][FOUR[0]] for lev in LEVELS])) for a in STRATEGIES}
    winner = 'A1' if selection['A1'] <= selection['A2']+1e-9 else 'A2'
    signs = np.random.default_rng(SEED).choice((-1.,1.), size=(DRAWS,30))
    family1 = {}
    h2 = {}
    for lev in LEVELS:
        a1,a2 = (outcomes[lev][ours][a] for a in STRATEGIES)
        family1[lev] = tests([('A1 vs Zero-Shot',a1,zeros[ours],EFFECT),('A2 vs Zero-Shot',a2,zeros[ours],EFFECT),
                              ('A1 vs A2',a1,a2,EFFECT)],signs)
        h2[lev] = {a: all(t['p_holm'] < .05 and t['mean_left_minus_right_mm'] < 0
                          for t in family1[lev] if t['contrast'] == a+' vs Zero-Shot' and t['metric'] in (FOUR[0], AXES[0]))
                   for a in STRATEGIES}
    family2 = tests([(lev+': ours_v2 vs const_sentinel', outcomes[lev][ours][winner], outcomes[lev][const][winner], FOUR)
                     for lev in LEVELS], signs)
    control = {}
    for a, arm in wrong.items():
        d = {split:{k: (arm['overall'] if split == 'overall' else arm['by_room'][split]['mean'])[k] -
                          (zeros[ours]['overall'] if split == 'overall' else zeros[ours]['by_room'][split]['mean'])[k]
                    for k in FOUR[:2]} for split in ('overall',*ROOMS)}
        control[a] = {'wrong_minus_zero_mm':d, 'both_errors_worse_overall': all(x > 0 for x in d['overall'].values())}
    return {'locked_strategy': winner, 'strategy_selection_rule': SELECTION_RULE, 'selection_scores_mm': selection,
            'h2_abs_and_x_significant_improvement': h2, 'family1_15_tests_per_protocol':family1,
            'family2_8_tests_joint_across_protocols':family2, 'wrong_room_vs_zero':control}


def render(s):
    a = s['analysis']; ours = MODELS[0]
    def row(lev,m,tag,arm):
        v = arm['overall']; p = arm['overall_pooled_root_rmse_xyz_mm']
        metrics = ' | '.join(f'{v[k]:.3f}' for k in FOUR)
        xyz = ' / '.join(f'{x:.3f}' for x in v['root_rmse_xyz_mm'])
        return f'| {lev} | {m} | {tag} | {metrics} | {xyz} | {p[0]:.3f} |'
    lines = ['# Few-shot room anchor calibration — E01–E03 LORO', '',
             f"CPU: {s['elapsed_s']:.2f} s including synthetic tests; Zero-Shot reproduction passed for both models.",
             '810 recordings, 30 subjects, 50 frames, 17 joints. No model retraining, target labels for route reconstruction, or external baselines.',
             f"**Locked strategy: {a['locked_strategy']}.** {a['strategy_selection_rule']} Scores: {a['selection_scores_mm']}.", '',
             '| Protocol | Model | Strategy | Abs | Root | Rel | PA | Macro root RMSE X/Y/Z | Pooled root RMSE X |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for m,z in s['zero_shot'].items():
        lines.append(row('Zero-Shot',m,'—',z))
    for lev,models in s['calibration'].items():
        for m,strats in models.items():
            for tag,arm in strats.items():
                lines.append(row(lev,m,tag,arm))
    lines += ['', 'All values in mm. Macro = first calculate a subject’s RMSE on their clips/frames for each eligible anchor, then average over anchors and over subjects. Pooled RMSE takes the square root after pooling squared errors.',
              'Same-room trials exclude every clip of the anchor subject. Each evaluated subject has 9 or 243 eligible anchors. SD uses population moments over eligible anchors; exact per-room results, per-anchor offsets and summaries are in summary.json.',
              '', '## A1 vs A2 — paired subject contrasts', '', '| Protocol | Metric | A1 − A2 (mm) | Holm p |', '|---|---|---:|---:|']
    for lev,experiments in a['family1_15_tests_per_protocol'].items():
        for t in experiments:
            if t['contrast'] == 'A1 vs A2':
                lines.append(f"| {lev} | {t['metric']} | {t['mean_left_minus_right_mm']:+.3f} | {t['p_holm']:.5f} |")
    lines += ['', 'Each family 1 applies Holm across 15 comparisons separately per protocol. Family 2 applies Holm jointly across both protocols and four metrics (8 comparisons).',
              'Two-sided Monte Carlo sign flips on the equal-weighted N=30 subject differences, seed 42, 10,000 draws, add-one p.',
              'The selected-strategy comparison to const_sentinel is descriptive of the selected configuration, not an independent confirmation of the strategy selection.',
              '', '## H2 vs Zero-Shot (Abs and X both improve with Holm p < .05)', '',
              '| Protocol | Strategy | Abs gain (mm) | Abs Holm p | X gain (mm) | X Holm p | Meets criterion |', '|---|---|---:|---:|---:|---:|---|']
    for lev, entries in a['h2_abs_and_x_significant_improvement'].items():
        for tag,ok in entries.items():
            t = {t['metric']:t for t in a['family1_15_tests_per_protocol'][lev] if t['contrast'] == tag+' vs Zero-Shot'}
            p,q=t[FOUR[0]],t[AXES[0]]
            lines.append(f"| {lev} | {tag} | {-p['mean_left_minus_right_mm']:+.3f} | {p['p_holm']:.5f} | {-q['mean_left_minus_right_mm']:+.3f} | {q['p_holm']:.5f} | {ok} |")
    lines += ['', '## Wrong-room control (E01 → E02 → E03 → E01)', '']
    for tag,x in a['wrong_room_vs_zero'].items():
        d=x['wrong_minus_zero_mm']['overall']
        lines.append(f"- {tag}, wrong-room minus Zero-Shot: Abs {d[FOUR[0]]:+.3f}, Root {d[FOUR[1]]:+.3f} mm. Both worse: {x['both_errors_worse_overall']}.")
    lines += ['', '## Internal reference — selected strategy vs const_sentinel', '',
              '| Protocol | Metric | Ours − const (mm) | Holm p |', '|---|---|---:|---:|']
    for t in a['family2_8_tests_joint_across_protocols']:
        lines.append(f"| {t['contrast'].split(':')[0]} | {t['metric']} | {t['mean_left_minus_right_mm']:+.3f} | {t['p_holm']:.5f} |")
    lines += ['', '## Remaining calibration vs Zero-Shot paired endpoints', '',
              '| Protocol | Contrast | Metric | Left − right (mm) | Raw p | Holm p |', '|---|---|---|---:|---:|---:|']
    for lev, experiments in a['family1_15_tests_per_protocol'].items():
        for t in experiments:
            if t['contrast'] != 'A1 vs A2':
                lines.append(f"| {lev} | {t['contrast']} | {t['metric']} | {t['mean_left_minus_right_mm']:+.3f} | {t['p']:.5f} | {t['p_holm']:.5f} |")
    panels = [(f'Zero-Shot / {m}', arm) for m,arm in s['zero_shot'].items()]
    panels += [(f'{lev} / {m} / {tag}', arm) for lev,models in s['calibration'].items()
               for m,strats in models.items() for tag,arm in strats.items()]
    panels += [(f'Wrong-room / ours_v2 / {tag}', arm) for tag,arm in s['wrong_room'].items()]

    def display(values, sd):
        return ' | '.join(f'{field(values,k):.3f} ± {field(sd,k):.3f}' for k in FIELDS)

    header = '| Abs | Root | Rel | PA | X RMSE | Y RMSE | Z RMSE |'
    lines += ['', '## Per-room metrics and anchor choice SD (mean ± SD, mm)', '',
              '| Condition | Room ' + header, '|---|---|' + '---:|'*7]
    for label, arm in panels:
        for room, data in arm['by_room'].items():
            lines.append(f"| {label} | {room} | {display(data['mean'], data['sd_across_room_anchor_trials'])} |")
    lines += ['', '## Per-subject paired metrics (mean ± anchor SD, mm)', '']
    for label, arm in panels:
        lines += [f'### {label}', '', '| Subject | Eligible anchors ' + header, '|---|---:|' + '---:|'*7]
        for subject, data in arm['by_subject'].items():
            lines.append(f"| {subject} | {data['n_eligible_anchors']} | {display(data['mean'], data['sd_across_anchors'])} |")
        lines.append('')
    return '\n'.join(lines)+'\n'


def run(started):
    require(OUT.resolve() == OUT and Path(__file__).resolve().parent == OUT, 'Unexpected output directory')
    gt,pred,v3,inputs = reconstruction()
    uncalibrated, validation = check_zero(history_eval(),gt,pred,v3)
    zero,results,wrong = all_trials(pred,gt,uncalibrated)
    analysis = analysis_results(zero,results,wrong)
    out = dict(protocol=dict(rooms=list(ROOMS),target_frames=FRAMES.tolist(),pred_shape=list(gt.shape),subjects=30,
                             v3_axis_config=v3['calibration'],device='CPU',sign_flip_draws=DRAWS,seed=SEED,
                             shared_wall_clock_limit_s=LIMIT,wrong_room_source_to_target={'E01':'E02','E02':'E03','E03':'E01'},
                             rmse_main='mean of subject RMS errors after averaging eligible anchor trials; pooled RMS also retained',
                             inputs=inputs,gt_source=str(DATA)+'/{room}/{subject}/{action}/ground_truth.npy'),
               zero_shot_validation=validation,zero_shot=zero,calibration=results,wrong_room=wrong,analysis=analysis,
               elapsed_s=time.monotonic()-started)
    report = render(out)
    for name, text in [('summary.json',json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n'),('report.md',report)]:
        path = OUT/name
        tmp = path.with_suffix(path.suffix+'.tmp')
        require(path.resolve() == path and tmp.resolve() == tmp, f'Unexpected output path: {path}')
        tmp.write_text(text,encoding='utf-8')
        os.replace(tmp,path)
    print(report,flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Invoke without arguments to run tests and evaluation under the shared watchdog.')
    run(float(sys.argv[2]))
