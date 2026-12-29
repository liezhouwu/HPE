"""Frozen E01–E03 A1 empirical-Bayes ablation; no training or target-domain tuning."""
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BENCH = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH / 'gemini'
OUT = GEMINI / 'FewShotRoomAnchorCalibEB'
PREV = GEMINI / 'FewShotRoomAnchorCalib' / 'run_room_anchor_calib.py'
ROOMS = ('E01', 'E02', 'E03')
WRONG_SOURCE = dict(zip(ROOMS, ('E03', 'E01', 'E02')))
BUDGETS = {'1_clip': None, '1_subject': 1, '2_subject': 2, '3_subject': 3}
ARMS = ('A1-Raw', 'A1-EB')
SEED, DRAWS, TIMEOUT = 42, 10_000, 480


def launch():
    started = time.monotonic()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    for label, args in [('synthetic tests', [str(OUT/'test_eb_calib.py')]),
                        ('reconstruction and evaluation', [str(OUT/'run_eb_calib.py'), '--worker', str(started)])]:
        remaining = TIMEOUT - (time.monotonic() - started)
        print(f'{label}: {remaining:.1f}s remaining in shared CPU budget', flush=True)
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, TIMEOUT)
            proc = subprocess.run([sys.executable, '-B', '-u', *args], env=env, timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f'480 s watchdog: stopped during {label}; no completed-run result.', file=sys.stderr)
            return 124
        if proc.returncode:
            return proc.returncode
    return 0


if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch())

import numpy as np


def load_previous():
    if PREV.resolve(strict=True) != PREV:
        raise ValueError(f'Unexpected historical source path: {PREV}')
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('frozen_room_anchor_calib', PREV)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    if tuple(previous.ROOMS) != ROOMS:
        raise ValueError('Historical reconstruction room scope mismatch')
    return previous


def source_variances(clip_mean_x):
    """Input is [two source rooms, subjects per room, clip means per subject]."""
    x = np.asarray(clip_mean_x, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != 2 or x.shape[1] < 2 or x.shape[2] < 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite clip X means in exactly two source rooms')
    center = x.mean(axis=(1, 2), keepdims=True)
    clip = x - center
    subj = clip.mean(axis=2)
    return dict(sigma_subj2_mm2=float(np.square(subj).sum()/(subj.size-2)),
                sigma_clip2_mm2=float(np.square(clip).sum()/(clip.size-2)),
                df_subject=subj.size-2, df_clip=clip.size-2)


def fold_variances(clip_mean_by_room, held):
    if held not in ROOMS:
        raise ValueError(f'Unexpected held room {held}')
    source = [r for r in ROOMS if r != held]
    x = np.stack([clip_mean_by_room[r] for r in source])
    if x.shape != (2, 10, 27):
        raise ValueError(f'{held}: expected 20 subjects / 540 source clips')
    out = source_variances(x)
    out.update(source_rooms=source, sigma_subj_mm=np.sqrt(out['sigma_subj2_mm2']).item(),
               sigma_clip_mm=np.sqrt(out['sigma_clip2_mm2']).item())
    return out


def shrink(delta, variance):
    d = np.asarray(delta, dtype=np.float64)
    v = float(variance)
    if v < 0 or not np.isfinite(v) or not np.isfinite(d).all():
        raise ValueError('Shrinkage requires finite deltas and finite nonnegative noise variance')
    # Enforce the exact zero boundary; epsilon only prevents a zero denominator.
    lam = np.where(np.abs(d) <= np.sqrt(v), 0., np.maximum(0., 1-v/(np.square(d)+1e-12)))
    return d*lam, lam


def anchor_design(people, actions, k):
    """Explicit anchor memberships plus a boolean [anchor, test subject] eligibility matrix."""
    people = tuple(people)
    if len(people) != 10 or len(set(people)) != 10 or len(actions) != 27:
        raise ValueError('Each room must contain 10 distinct subjects and 27 clips per subject')
    if k is None:
        index = np.repeat(np.arange(10), 27).reshape(-1, 1)
        ids = [([p], str(a)) for p in people for a in actions]
    else:
        if k not in (1,2,3):
            raise ValueError(f'Invalid K: {k}')
        index = np.array(list(combinations(range(10), k)))
        ids = [([people[j] for j in row], None) for row in index]
    keep = ~np.any(index[:, :, None] == np.arange(10), axis=1)
    expected = {None:(270,243),1:(10,9),2:(45,36),3:(120,84)}[k]
    if (len(ids) != expected[0] or not np.all(keep.sum(0) == expected[1])
            or not np.all(keep.sum(1) == 10-(k or 1))):
        raise ValueError(f'Invalid eligibility for K={k}')
    return index, ids, keep


def anchor_delta(clip_residual, k, index):
    if clip_residual.shape != (10,27):
        raise ValueError('Expected aligned [10 subjects,27 actions] clip X corrections')
    if k is None:
        return clip_residual.reshape(-1)
    return clip_residual.mean(1)[index].mean(1)


def x_offsets(values):
    xyz = np.zeros((len(values),3))
    xyz[:, 0] = values
    return xyz


def deltas_summary(delta, lam, variance):
    return dict(n_anchor_settings=len(lam), variance_mm2=variance,
                mean_lambda=float(lam.mean()), zero_lambda_fraction=float((lam == 0.).mean()),
                raw_delta_mean_mm=float(delta.mean()), raw_delta_sd_mm=float(delta.std()),
                eb_delta_mean_mm=float((delta*lam).mean()), eb_delta_sd_mm=float((delta*lam).std()))


def trial_pair(prev, error, rel_pa, test_people, ids, keep, delta, variance):
    corrected, lam = shrink(delta, variance)
    pair = {}
    for arm, correction in zip(ARMS, (delta, corrected)):
        xyz = x_offsets(correction)
        cube = np.full((len(delta),10,7), np.nan)
        for j in range(10):
            allowed = keep[:, j]
            cube[allowed, j] = prev.trial_errors(error[j], xyz[allowed], rel_pa[j])
        pair[arm] = (test_people, cube, ids, xyz)
    return pair, deltas_summary(delta, lam, variance), lam


def consume(prev, panels, diags):
    out = {arm:prev.summarize_trials(byroom) for arm,byroom in panels.items()}
    for room, (info, lam) in diags.items():
        for arm, score in out.items():
            rows = score['by_room'][room]['anchor_trials']
            raw = out[ARMS[0]]['by_room'][room]['anchor_trials']
            for i,row in enumerate(rows):
                row['anchor_subjects'] = row.pop('anchor_subject')
                if arm == ARMS[1]:
                    row['lambda'] = float(lam[i])
                    row['raw_delta_x_mm'] = raw[i]['applied_offset_xyz_mm'][0]
    return out


def evaluate(prev, gt, predictions, raw_metrics):
    people_by_room, gt_clip, designs = {}, {}, {}
    for room in ROOMS:
        m = prev.ROOM == room
        people = np.unique(prev.PERSON[m]).tolist()
        wanted = [(room,p,a) for p in people for a in prev.ACTIONS]
        np.testing.assert_array_equal(prev.KEYS[m], wanted, err_msg=f'{room}: recording order')
        gt_clip[room] = gt[m,:,0,0].mean(1).reshape(10,27)
        people_by_room[room] = people
        designs[room] = {tag:anchor_design(people,prev.ACTIONS,k) for tag,k in BUDGETS.items()}
    var = {r:fold_variances(gt_clip,r) for r in ROOMS}
    zero = {m:prev.summarize_trials(prev.no_calibration(raw)) for m,raw in raw_metrics.items()}
    outcomes = {tag:{} for tag in BUDGETS}
    diagnostics = {tag:{} for tag in BUDGETS}
    for model, pred in predictions.items():
        error, rel_pa, res = {}, {}, {}
        raw = raw_metrics[model]
        for room in ROOMS:
            m = prev.ROOM == room
            error[room] = (pred[m]-gt[m]).reshape(10,27,50,17,3)
            res[room] = -error[room][:,:,:,0,0].mean(2)
            rel_pa[room] = np.stack([raw[key][m].reshape(10,27).mean(1) for key in prev.FOUR[2:]],axis=1)
        for tag,k in BUDGETS.items():
            panels, diag = {arm:{} for arm in ARMS}, {}
            for room in ROOMS:
                index, ids, keep = designs[room][tag]
                delta = anchor_delta(res[room], k, index)
                v = var[room]['sigma_clip2_mm2'] if k is None else var[room]['sigma_subj2_mm2']/k
                pair, d, lam = trial_pair(prev,error[room],rel_pa[room],people_by_room[room],ids,keep,delta,v)
                for arm in ARMS:
                    panels[arm][room] = pair[arm]
                diag[room] = (d,lam)
            outcomes[tag][model] = consume(prev,panels,diag)
            diagnostics[tag][model] = {r:d for r,(d,_) in diag.items()}
            print(f'{model}: finished {tag}',flush=True)
        if model == 'ours_v2':
            panels, wrong_diag = {arm:{} for arm in ARMS}, {}
            for dst,src in WRONG_SOURCE.items():
                index, ids, _ = designs[src]['1_subject']
                delta = anchor_delta(res[src],1,index)
                # Keep only the receiving fold's source-only noise prior; all ten recipient subjects are eligible.
                pair,d,lam = trial_pair(prev,error[dst],rel_pa[dst],people_by_room[dst],ids,
                                        np.ones((10,10),bool),delta,var[dst]['sigma_subj2_mm2'])
                for arm in ARMS:
                    panels[arm][dst] = pair[arm]
                wrong_diag[dst] = (dict(d,anchor_source_room=src),lam)
            wrong = consume(prev,panels,wrong_diag)
            wrong_diagnostics = {r:d for r,(d,_) in wrong_diag.items()}
    return var, zero, outcomes, diagnostics, wrong, wrong_diagnostics


def statistics(prev, zero, outcomes, wrong):
    signs = np.random.default_rng(SEED).choice((-1.,1.),size=(DRAWS,30))
    metrics = (*prev.FOUR[:2], prev.AXES[0])
    ours, const = 'ours_v2', 'const_sentinel'
    f1 = {tag:prev.tests([('A1-EB vs Zero-Shot',d[ours][ARMS[1]],zero[ours],metrics),
                          ('A1-EB vs A1-Raw',d[ours][ARMS[1]],d[ours][ARMS[0]],metrics)], signs)
          for tag,d in outcomes.items()}
    f2 = prev.tests([(tag+': ours_v2 vs const_sentinel',d[ours][ARMS[1]],d[const][ARMS[1]],prev.FOUR)
                     for tag,d in outcomes.items()],signs)
    controls = {}
    for arm,data in wrong.items():
        controls[arm] = {part:{k:(data['overall'] if part=='overall' else data['by_room'][part]['mean'])[k]
                                  -(zero[ours]['overall'] if part=='overall' else zero[ours]['by_room'][part]['mean'])[k]
                                for k in prev.FOUR[:2]} for part in ('overall', *ROOMS)}
    return dict(family1_six_tests_per_budget=f1, family2_sixteen_tests_joint=f2, wrong_room_minus_zero_shot_mm=controls)


def report(prev, s):
    def render_metrics(m):
        return ' | '.join(f'{m[k]:.3f}' for k in prev.FOUR)

    def xyz(xs):
        return ' / '.join(f'{x:.3f}' for x in xs)

    def overall_line(tag,m,arm,data):
        v = data['overall']
        return f"| {tag} | {m} | {arm} | {render_metrics(v)} | {xyz(v['root_rmse_xyz_mm'])} | {xyz(data['overall_pooled_root_rmse_xyz_mm'])} |"

    lines = ['# E01–E03 A1-EB room anchor calibration', '',
             f"Shared CPU run: {s['elapsed_s']:.2f} s including tests; both Zero-Shot metric gates passed.",
             'Each target fold estimates its variances only from the other two rooms. A1 shifts X alone, keeps native Y/Z, and never scores an anchor subject in a same-room trial.',
             'Macro RMSE averages within-subject trial RMSE over eligible anchors and then subjects; pooled RMSE takes the square root after pooling squared errors.',
             'Abs/Root/Rel/PA and XYZ errors are in mm. Rel and PA are invariant to the global translation.', '',
             '## Core results', '', '| Budget | Model | Arm | Abs | Root | Rel | PA | Macro XYZ RMSE | Pooled XYZ RMSE |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for m,z in s['zero_shot'].items():
        lines.append(overall_line('Zero-Shot',m,'—',z))
    for tag,models in s['calibration'].items():
        for m,d in models.items():
            for arm,data in d.items():
                lines.append(overall_line(tag,m,arm,data))
    lines += ['', '## Source-only fold noise estimates', '',
              '| Held | Source rooms | Subject σ (mm) | Subject σ² (mm²), df=18 | Clip σ (mm) | Clip σ² (mm²), df=538 |',
              '|---|---|---:|---:|---:|---:|']
    for r,d in s['source_variances'].items():
        lines.append(f"| {r} | {', '.join(d['source_rooms'])} | {d['sigma_subj_mm']:.3f} | {d['sigma_subj2_mm2']:.3f} | {d['sigma_clip_mm']:.3f} | {d['sigma_clip2_mm2']:.3f} |")
    lines += ['', '## Shrinkage diagnostics', '',
              '| Budget | Model | Held | Mean λ | Fraction λ=0 | Used v (mm²) |', '|---|---|---|---:|---:|---:|']
    for tag,models in s['shrinkage'].items():
        for m,rooms in models.items():
            for r,d in rooms.items():
                lines.append(f"| {tag} | {m} | {r} | {d['mean_lambda']:.4f} | {d['zero_lambda_fraction']:.2%} | {d['variance_mm2']:.3f} |")
    lines += ['', '## Family 1 — EB vs Zero-Shot and Raw', '',
              'Negative differences favor EB. Paired subject differences use N=30, 10,000 two-sided sign flips, seed 42, add-one p; Holm over six tests within each budget.', '',
              '| Budget | Contrast | Metric | Difference (mm) | Raw p | Holm p |', '|---|---|---|---:|---:|---:|']
    stats = s['statistics']
    for tag,rows in stats['family1_six_tests_per_budget'].items():
        for r in rows:
            lines.append(f"| {tag} | {r['contrast']} | {r['metric']} | {r['mean_left_minus_right_mm']:+.3f} | {r['p']:.5f} | {r['p_holm']:.5f} |")
    lines += ['', '## Family 2 — ours_v2 vs const_sentinel, both with EB', '',
              'Holm correction is joint across four endpoints and all four budgets (16 tests). Negative differences favor ours_v2.', '',
              '| Budget | Metric | Difference (mm) | Raw p | Holm p |', '|---|---|---:|---:|---:|']
    for r in stats['family2_sixteen_tests_joint']:
        lines.append(f"| {r['contrast'].split(':')[0]} | {r['metric']} | {r['mean_left_minus_right_mm']:+.3f} | {r['p']:.5f} | {r['p_holm']:.5f} |")
    lines += ['', '## Wrong-room 1-Subject control — ours_v2', '',
              'An offset from the donor room is applied to all receiver subjects. EB uses the receiver fold’s source-only prior. Differences are relative to Zero-Shot.', '',
              '| Arm | Receiving room | Donor | Δ Abs (mm) | Δ Root (mm) | EB mean λ / fraction zero |', '|---|---|---|---:|---:|---:|']
    for arm, splits in stats['wrong_room_minus_zero_shot_mm'].items():
        for r,d in splits.items():
            diag = s['wrong_room_shrinkage'].get(r)
            tail = f"{diag['mean_lambda']:.4f} / {diag['zero_lambda_fraction']:.2%}" if diag and arm == ARMS[1] else '—'
            lines.append(f"| {arm} | {r} | {WRONG_SOURCE.get(r,'—')} | {d[prev.FOUR[0]]:+.3f} | {d[prev.FOUR[1]]:+.3f} | {tail} |")
    lines += ['', '## Per-room results and SD over anchor choices', '',
              'Each anchor SD is the population SD of a room’s trial-level mean over eligible test subjects. Per-subject means and SDs, XYZ SD and individual anchor offsets and coefficients are in `summary.json`.', '',
              '| Budget | Model | Arm | Room | Abs | Root | Rel | PA | Macro XYZ RMSE | Pooled XYZ RMSE | Anchor SD Abs / Root / X |',
              '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    panels = [('Zero-Shot',m,'—',d) for m,d in s['zero_shot'].items()]
    panels += [(tag,m,a,d) for tag,models in s['calibration'].items() for m,arms in models.items() for a,d in arms.items()]
    panels += [('Wrong-room','ours_v2',a,d) for a,d in s['wrong_room'].items()]
    for tag,m,arm,data in panels:
        for r,d in data['by_room'].items():
            v,sd = d['mean'],d['sd_across_room_anchor_trials']
            lines.append(f"| {tag} | {m} | {arm} | {r} | {render_metrics(v)} | {xyz(v['root_rmse_xyz_mm'])} | {xyz(d['pooled_root_rmse_xyz_mm'])} | {xyz((sd[prev.FOUR[0]],sd[prev.FOUR[1]],sd['root_rmse_xyz_mm'][0]))} |")
    return '\n'.join(lines)+'\n'


def run(started):
    if Path(__file__).resolve().parent != OUT:
        raise ValueError(f'Unexpected output directory: {OUT}')
    prev = load_previous()
    gt,pred,ledger,inputs = prev.reconstruction()
    raw,validation = prev.check_zero(prev.history_eval(),gt,pred,ledger)
    var,zero,result,diag,wrong,wrong_diag = evaluate(prev,gt,pred,raw)
    s = dict(protocol=dict(rooms=list(ROOMS), input_paths=[str(PREV),*inputs], gt_source=str(prev.DATA)+'/{room}/{subject}/{action}/ground_truth.npy',
                           shape=list(gt.shape), target_frames=prev.FRAMES.tolist(), subjects=30, cpu_only=True,
                           seed=SEED, draws=DRAWS, hard_limit_seconds=TIMEOUT,
                           budgets={tag:dict(k=k or 1,anchor_unit='clip' if k is None else 'subject',
                                             n_trials_per_room=n,eligibility_per_test_subject=t)
                                    for (tag,k),(n,t) in zip(BUDGETS.items(),[(270,243),(10,9),(45,36),(120,84)])},
                           rmse_macro='Mean over eligible anchors within each subject, then equal-weight average over subjects',
                           rmse_pooled='Square root of pooled mean square over trials/clips/frames',
                           wrong_room_source_to_target={src:dst for dst,src in WRONG_SOURCE.items()}),
             zero_shot_validation=validation, source_variances=var, zero_shot=zero, calibration=result, shrinkage=diag,
             wrong_room=wrong, wrong_room_shrinkage=wrong_diag, statistics=statistics(prev,zero,result,wrong),
             elapsed_s=time.monotonic()-started)
    text = report(prev,s)
    for name,value in [('summary.json',json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False)+'\n'),('report.md',text)]:
        path = OUT/name
        tmp = path.with_name(name+'.tmp')
        if path.resolve() != path or tmp.resolve() != tmp:
            raise ValueError(f'Unexpected output path or redirect: {path}')
        tmp.write_text(value,encoding='utf-8')
        os.replace(tmp,path)
    print(text.split('## Per-room results',1)[0],flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Invoke without arguments to run the tests and evaluation under one watchdog.')
    run(float(sys.argv[2]))
