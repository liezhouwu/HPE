"""Step 22 Setting 2, using frozen Step 21 E04 predictions and H2b calibration."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini')
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'Step22_E04AnchorCalib'
STEP21 = GEMINI / 'Step21_E04BlindEval'
ARCHIVE = STEP21 / 'outputs' / 'ours_only' / 'step21_e04_results.json'
EB_SCRIPT = GEMINI / 'FewShotRoomAnchorCalibEB' / 'run_eb_calib.py'
TIMEOUT = 480


def launch():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    for name, args in [('单元测试', [str(OUT / 'test_e04_anchor_calib.py')]),
                       ('正式评估', [str(OUT / 'run_e04_anchor_calib.py'), '--worker'])]:
        print(f'{name}，超时 {TIMEOUT} 秒', flush=True)
        try:
            result = subprocess.run([str(PYTHON), '-B', '-X', 'utf8', '-u', *args], env=env,
                                    cwd=GEMINI, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            print(f'{name}达到 {TIMEOUT} 秒，已中止。', file=sys.stderr)
            return 124
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch())

import numpy as np

sys.dont_write_bytecode = True
HELD = 'E04'
SOURCES = ('E01', 'E02', 'E03')
PEOPLE = tuple(f'S{i:02}' for i in range(31, 41))
ACTIONS = tuple(f'A{i:02}' for i in range(1, 28))
KEYS = np.array([(HELD, subject, action) for subject in PEOPLE for action in ACTIONS])
FRAMES = np.linspace(10, 285, 50, dtype=int)
SHAPE = (270, 50, 17, 3)
MODELS = ('ours_v2', 'const_sentinel')
ARMS = ('A1-Raw', 'A1-EB')
FOUR = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')
SCORE_NAMES = dict(zip(FOUR, ('Abs MPJPE', 'Root Err', 'Rel MPJPE', 'PA MPJPE')))
BUDGETS = {'1_clip': None, '1_subject': 1, '2_subject': 2, '3_subject': 3}
TRIAL_COUNTS = dict(zip(BUDGETS, (243, 9, 36, 84)))
REF = dict(zip(MODELS, ([353.179, 326.645, 114.709, 97.514, 321.088, 65.328, 121.781],
                        [357.575, 329.616, 117.966, 101.548, 321.088, 68.099, 128.915])))
SIGNS = 2 * ((np.arange(1024)[:, None] >> np.arange(10)) & 1) - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_file(path, name):
    require(path.resolve(strict=True) == path, f'Unexpected resolved module path {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_flip(deltas):
    d = np.asarray(deltas, dtype=np.float64)
    require(d.shape == (10,) and np.isfinite(d).all(), 'Need ten finite paired subject differences')
    observed = abs(d.sum())
    tolerance = 8 * np.finfo(float).eps * np.abs(d).sum()
    count = int(np.count_nonzero(np.abs(SIGNS @ d) >= observed - tolerance))
    return count / len(SIGNS), count


def guard_gt_only(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    components = {x.casefold() for x in path.parts}
    if components & {'env_lag4', 'csi_cache', 'cache_e04'}:
        raise PermissionError(f'Out-of-scope cache {path}')
    if path.is_relative_to(DATA_ROOT):
        relative = path.relative_to(DATA_ROOT).parts
        require(len(relative) == 4 and relative[-1] == 'ground_truth.npy', f'GT-only evaluation: {path}')


def read_e04():
    sys.path.insert(0, str(STEP21))
    try:
        from e04_io import Access, DATA, HELD as rows, KEYS as step_keys, FRAMES as step_frames, SEEDS, VERSION, load_prediction
        from eval_e04_final import load_eval_pose
    finally:
        sys.path.pop(0)
    require(DATA == DATA_ROOT, 'Step 21 data root mismatch')
    np.testing.assert_array_equal(step_keys[rows], KEYS)
    np.testing.assert_array_equal(step_frames, FRAMES)
    archive = json.loads(ARCHIVE.read_text(encoding='utf-8'))
    require((archive['version'], archive['mode'], archive['scope'], archive['clips'], archive['subjects'])
            == (VERSION, 'full', 'ours_only', 270, list(PEOPLE)), f'Unexpected archive metadata {ARCHIVE}')
    np.testing.assert_array_equal(archive['target_frames'], FRAMES)
    access = Access('full', 'evaluation')
    frozen = load_prediction(access, 'ours_v2_E04', SEEDS)
    gt = load_eval_pose(access)
    pred = dict(zip(MODELS, (frozen['pred'], frozen['const_sentinel'])))
    for name, arr in {'GT': gt, **pred}.items():
        require(arr.shape == SHAPE and np.isfinite(arr).all(), f'Bad E04 array {name}: {arr.shape}')
    return gt, pred, archive


def pool_source_variance(clip_x):
    x = np.asarray(clip_x, dtype=float)
    require(x.shape == (3, 10, 27) and np.isfinite(x).all(), 'Expected 810 source GT clip means')
    centered = x - x.mean(axis=(1, 2), keepdims=True)
    subject = centered.mean(axis=2)
    df_subject, df_clip = subject.size - len(SOURCES), centered.size - len(SOURCES)
    subject_var = float(np.square(subject).sum() / df_subject)
    clip_var = float(np.square(centered).sum() / df_clip)
    return dict(source_rooms=list(SOURCES), df_subject=df_subject, df_clip=df_clip,
                sigma_subj2_mm2=subject_var, sigma_clip2_mm2=clip_var,
                sigma_subj_mm=float(np.sqrt(subject_var)), sigma_clip_mm=float(np.sqrt(clip_var)),
                room_means_x_mm=x.mean(axis=(1, 2)).tolist(), basis='ground_truth_pelvis_x')


def zero_trials(prev, raw):
    dims = np.column_stack([*[raw[k].reshape(10, 27).mean(1) for k in FOUR],
                            np.sqrt(raw['root_mse_xyz_mm2'].reshape(10, 27, 3).mean(1))])
    return prev.summarize_trials({HELD: (PEOPLE, dims[None], [], None)})


def check_zero(prev, harness, gt, pred, archive):
    metrics, summaries, validation = {}, {}, {}
    for model, p in pred.items():
        raw = harness.metric_arrays(p, gt)
        summary = zero_trials(prev, raw)
        actual = np.r_[[summary['overall'][k] for k in FOUR], summary['overall_pooled_root_rmse_xyz_mm']]
        saved = archive['scores'][model]['overall']
        reference = np.r_[[saved[k] for k in FOUR], saved['root_rmse_xyz_mm']]
        for ref in (reference, REF[model]):
            require(np.all(np.abs(actual - ref) < 0.05),
                    f'Zero-Shot failed for {model}: got {actual}, expected {ref}. Archive: {ARCHIVE}')
        for subject, entry in summary['by_subject'].items():
            q = entry['mean']
            historical = archive['scores'][model]['by_subject'][subject]
            np.testing.assert_allclose(np.r_[[q[k] for k in FOUR], q['root_rmse_xyz_mm']],
                                       np.r_[[historical[k] for k in FOUR], historical['root_rmse_xyz_mm']],
                                       rtol=0, atol=.05, err_msg=f'{model} {subject} archive mismatch')
        metrics[model], summaries[model] = raw, summary
        validation[model] = dict(passed=True, observed_mm=actual.tolist(), archive_mm=reference.tolist(),
                                 archive_delta_mm=(actual-reference).tolist(), rounded_delta_mm=(actual-REF[model]).tolist())
        print(f'{model} Zero-Shot PASS {actual.round(6).tolist()}', flush=True)
    return metrics, summaries, validation


def offset_stats(delta):
    magnitude = np.abs(delta)
    return dict(mean=float(magnitude.mean()), sd=float(magnitude.std()), median=float(np.median(magnitude)),
                p10=float(np.quantile(magnitude, .1)), p90=float(np.quantile(magnitude, .9)), max=float(magnitude.max()))


def verify_translation(harness, pred, gt, raw, offsets):
    """Directly score an X translation on all clips at the largest absolute used offset."""
    value = float(offsets[np.argmax(np.abs(offsets))])
    moved = np.asarray(pred, dtype=float).copy()
    moved[..., 0] += value
    np.testing.assert_array_equal(moved[..., 1:], pred[..., 1:])
    checked = harness.metric_arrays(moved, gt)
    drift = {k:float(np.max(np.abs(checked[k]-raw[k]))) for k in FOUR[2:]}
    require(max(drift.values()) < 1e-6, f'Translation invariance failed at {value} mm: {drift}')
    return dict(checked_offset_x_mm=value, max_clip_metric_drift_mm=drift)


def run_trial_pair(eb, prev, harness, gt, pred, raw, error, rel_pa, ids, keep, delta, variance):
    pairs, diag, lam = eb.trial_pair(prev, error, rel_pa, PEOPLE, ids, keep, delta, variance)
    results = eb.consume(prev, {arm: {HELD: panel} for arm, panel in pairs.items()}, {HELD: (diag, lam)})
    for arm, score in results.items():
        _, cube, _, xyz = pairs[arm]
        np.testing.assert_array_equal(np.isfinite(cube[..., 0]), keep)
        np.testing.assert_allclose(np.nanmean(cube[..., 2:4], axis=0), rel_pa, atol=1e-6, rtol=0)
        checked = verify_translation(harness, pred, gt, raw, xyz[:, 0])
        scale = lam if arm == 'A1-EB' else np.ones_like(lam)
        score.update(mean_lambda=float(scale.mean()), zero_lambda_fraction=float((scale == 0).mean()),
                     abs_delta_cal_mm=offset_stats(xyz[:, 0]), translation_check=checked)
    return results


def paired_tests(prev, comparisons):
    rows = []
    for label, left, right, endpoints in comparisons:
        require(set(left['by_subject']) == set(right['by_subject']) == set(PEOPLE), 'Bad paired cohort')
        for name in endpoints:
            d = np.array([left['by_subject'][s]['mean'][name]-right['by_subject'][s]['mean'][name] for s in PEOPLE])
            p, count = exact_flip(d)
            rows.append(dict(contrast=label, metric=name, mean_delta_mm=float(d.mean()),
                             win_count=int((d < 0).sum()), n_subjects=10, exact_count=count,
                             exact_p=p, raw_p=p, by_subject_delta_mm=dict(zip(PEOPLE, d.tolist()))))
    for row, adjusted in zip(rows, prev.holm([row['exact_p'] for row in rows])):
        row['holm_p'] = float(adjusted)
    return rows


def tests_and_controls(prev, zeros, result, wrong):
    primary = FOUR[:2]
    ours, const = MODELS
    eb_arm, raw_arm = 'A1-EB', 'A1-Raw'
    stats = dict(
        family1_eb_vs_zero=paired_tests(prev, [(b, a[ours][eb_arm], zeros[ours], primary) for b, a in result.items()]),
        family2_eb_vs_raw=paired_tests(prev, [(b, a[ours][eb_arm], a[ours][raw_arm], primary) for b, a in result.items()]),
        family3_ours_vs_sentinel=paired_tests(prev, [(b, a[ours][eb_arm], a[const][eb_arm], FOUR) for b, a in result.items()]),
        extra_raw_vs_zero=paired_tests(prev, [(b, a[ours][raw_arm], zeros[ours], primary) for b, a in result.items()]),
    )
    stats['wrong_room_vs_correct_extra_family'] = paired_tests(prev, [
        (f'{model} / {arm} / {room}', arms[arm], result['1_subject'][model][arm], primary)
        for room, models in wrong.items() for model, arms in models.items() for arm in ARMS])
    for room, models in wrong.items():
        for model, arms in models.items():
            for arm, summary in arms.items():
                summary['delta_vs_zero_mm'] = {k:summary['overall'][k]-zeros[model]['overall'][k] for k in primary}
                summary['delta_vs_correct_room_mm'] = {k:summary['overall'][k]-result['1_subject'][model][arm]['overall'][k]
                                                        for k in primary}
    return stats


def evaluate(eb, prev, harness, gt, pred, raw, source_gt, source_pred, prior):
    results = {budget: {} for budget in BUDGETS}
    wrong = {room: {} for room in SOURCES}
    for model in MODELS:
        e = (pred[model] - gt).reshape(10, 27, 50, 17, 3)
        residual = -e[:, :, :, 0, 0].mean(2)
        rel_pa = np.column_stack([raw[model][k].reshape(10, 27).mean(1) for k in FOUR[2:]])
        for budget, k in BUDGETS.items():
            index, ids, keep = eb.anchor_design(PEOPLE, ACTIONS, k)
            require(np.all(keep.sum(0) == TRIAL_COUNTS[budget]), f'Invalid query eligibility {budget}')
            delta = eb.anchor_delta(residual, k, index)
            noise = prior['sigma_clip2_mm2'] if k is None else prior['sigma_subj2_mm2']/k
            results[budget][model] = run_trial_pair(eb, prev, harness, gt, pred[model], raw[model],
                                                    e, rel_pa, ids, keep, delta, noise)
        for donor in SOURCES:
            mask = prev.ROOM == donor
            donor_people = tuple(np.unique(prev.PERSON[mask]))
            require(set(donor_people).isdisjoint(PEOPLE), f'Wrong-room scope mismatch {donor}')
            index, ids, _ = eb.anchor_design(donor_people, ACTIONS, 1)
            clip_residual = (source_gt[mask, :, 0, 0] - source_pred[model][mask, :, 0, 0]).mean(1).reshape(10, 27)
            delta = eb.anchor_delta(clip_residual, 1, index)
            wrong[donor][model] = run_trial_pair(eb, prev, harness, gt, pred[model], raw[model],
                                                 e, rel_pa, ids, np.ones((10, 10), dtype=bool),
                                                 delta, prior['sigma_subj2_mm2'])
        print(f'{model} · 4 种锚点预算和 3 个错房对照完成', flush=True)
    return results, wrong


def render(s):
    def f(values):
        return ' / '.join(f'{x:.3f}' for x in values)

    def table_line(budget, model, arm, score):
        row = score['overall']
        values = ' | '.join(f'{row[k]:.3f}' for k in FOUR)
        pooled = f(score['overall_pooled_root_rmse_xyz_mm'])
        macro = f(row['root_rmse_xyz_mm'])
        lam = f"{score['mean_lambda']:.4f}" if 'mean_lambda' in score else '—'
        return f'| {budget} | {model} | {arm} | {values} | {pooled} | {macro} | {lam} |'

    lines = ['# MM-Fi P3 Step 22 · E04 房间锚点标定', '', '## Zero-Shot 复现和源域方差', '',
             f"CPU 评估耗时 {s['elapsed_s']:.2f} 秒。E04 采用 Step 21 冻结预测，270 段录像和 S31–S40 共 10 名受试者。",
             '两模型的四项指标和 pooled XYZ RMSE 均通过 <0.05 mm 的复现门槛。', '',
             '| 模型 | 四项指标（Abs / Root / Rel / PA） | Pooled XYZ RMSE | 对存档最大偏差（mm） |',
             '|---|---:|---:|---:|']
    for model, check in s['zero_shot_validation'].items():
        obs = check['observed_mm']
        lines.append(f"| {model} | {f(obs[:4])} | {f(obs[4:])} | {max(map(abs,check['archive_delta_mm'])):.9f} |")
    v = s['source_variance']
    lines += ['', f"E01–E03 房内去中心的 GT 骨盆 X 得到 σ²_subj = **{v['sigma_subj2_mm2']:.3f} mm²**（df={v['df_subject']}），"
              f"σ²_clip = **{v['sigma_clip2_mm2']:.3f} mm²**（df={v['df_clip']}）。两模型共享这组方差。",
              '单段锚点使用 σ²_clip，K 人锚点使用 σ²_subj/K。A1 使用锚点骨盆 X 的 GT−预测均值，EB 沿用 H2b 正部收缩公式。', '',
              '## E04 主结果', '',
              '| 预算 | 模型 | 方法 | Abs MPJPE | Root Err | Rel MPJPE | PA MPJPE | Pooled XYZ RMSE | Macro XYZ RMSE | 平均 λ |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for model, score in s['zero_shot'].items():
        lines.append(table_line('Zero-Shot', model, '—', score))
    for budget, models in s['calibration'].items():
        for model, arms in models.items():
            for arm, score in arms.items():
                lines.append(table_line(budget, model, arm, score))
    lines += ['', '误差单位为 mm。Macro 先对单个查询受试者的合格锚点试验取均值，再对受试者等权平均。Pooled RMSE 汇总平方误差后开方。',
              '四种预算的每人合格试验数依次为 243 / 9 / 36 / 84。全部支持集按受试者排除查询对象。', '',
              '### EB 收缩诊断', '', '| 预算 | 模型 | 平均 λ | λ=0 | 平均绝对 X 校正（mm） |', '|---|---|---:|---:|---:|']
    for budget, models in s['calibration'].items():
        for model, arms in models.items():
            d = arms['A1-EB']
            lines.append(f"| {budget} | {model} | {d['mean_lambda']:.4f} | {d['zero_lambda_fraction']:.1%} | {d['abs_delta_cal_mm']['mean']:.3f} |")
    labels = dict(family1_eb_vs_zero='Family 1 · EB vs Zero-Shot', family2_eb_vs_raw='Family 2 · EB vs Raw',
                  family3_ours_vs_sentinel='Family 3 · ours_v2 vs const_sentinel（同用 EB）',
                  extra_raw_vs_zero='额外比较 · Raw vs Zero-Shot', wrong_room_vs_correct_extra_family='错房 vs E04 锚点 · 独立探索性检验族')
    lines += ['', '## 配对检验', '', '以左组减右组计差，负数有利于左组。双侧精确枚举 1024 种符号，无 +1。Holm 在每个表内独立校正。']
    for family, tests in s['statistics'].items():
        lines += ['', f'### {labels[family]}（{len(tests)} 项）', '',
                  '| 预算或条件 | 指标 | 差值（mm） | 左组胜场 | Exact p | Holm p |', '|---|---|---:|---:|---:|---:|']
        for t in tests:
            lines.append(f"| {t['contrast']} | {SCORE_NAMES[t['metric']]} | {t['mean_delta_mm']:+.3f} | {t['win_count']}/10 | {t['exact_p']:.6f} | {t['holm_p']:.6f} |")
    lines += ['', '## 错房锚点对照', '',
              '逐个枚举供体房间的 10 名 1-Subject 锚点。校正量来自供体相对于各自 E01–E03 LORO 冻结预测的残差，施加到全部 10 名 E04 查询受试者。EB 使用 E04 接收折的源域先验。', '',
              '| 供体 | 模型 | 方法 | Abs | Root | 相对 Zero-Shot ΔAbs / ΔRoot | 相对 E04 锚点 ΔAbs / ΔRoot |',
              '|---|---|---|---:|---:|---:|---:|']
    for donor, models in s['wrong_room'].items():
        for model, arms in models.items():
            for arm, d in arms.items():
                z = ' / '.join(f"{d['delta_vs_zero_mm'][k]:+.3f}" for k in FOUR[:2])
                c = ' / '.join(f"{d['delta_vs_correct_room_mm'][k]:+.3f}" for k in FOUR[:2])
                lines.append(f"| {donor} | {model} | {arm} | {d['overall'][FOUR[0]]:.3f} | {d['overall'][FOUR[1]]:.3f} | {z} | {c} |")
    lines += ['', '## 结论与检查', '']
    for family in ('family1_eb_vs_zero', 'family2_eb_vs_raw', 'family3_ours_vs_sentinel', 'extra_raw_vs_zero'):
        rows = s['statistics'][family]
        better = sum(t['holm_p'] < .05 and t['mean_delta_mm'] < 0 for t in rows)
        worse = sum(t['holm_p'] < .05 and t['mean_delta_mm'] > 0 for t in rows)
        lines.append(f'- {labels[family]} 共 {len(rows)} 项，左组经校正显著改善 {better} 项，显著恶化 {worse} 项。')
    counts = s['statistics']['wrong_room_vs_correct_extra_family']
    n = sum(t['holm_p'] < .05 and t['mean_delta_mm'] > 0 for t in counts)
    lines.append(f'- 错房对照中有 {n}/{len(counts)} 项经独立 Holm 校正后显著劣于 E04 锚点。')
    degraded = [f'{b}/{m}/{a}' for b, models in s['calibration'].items() for m, arms in models.items()
                for a, d in arms.items() if d['overall'][FOUR[0]] > s['zero_shot'][m]['overall'][FOUR[0]]]
    lines.append('- Abs 高于 Zero-Shot 的条件为 ' + ('、'.join(degraded) if degraded else '零组') + '。')
    pegged = [f'{b}/{m}' for b, models in s['calibration'].items() for m, a in models.items()
              if a['A1-EB']['zero_lambda_fraction'] == 1.]
    lines.append('- 全部锚点收缩至零的 EB 条件为 ' + ('、'.join(pegged) if pegged else '零组') + '。')
    lines.append('- 每个条件用最大绝对 X 校正量在全部 270 段上直接重算了 Rel 和 PA，逐段漂移均小于 1e-6 mm。')
    return '\n'.join(lines) + '\n'


def run():
    start = time.monotonic()
    require(Path(__file__).resolve().parent == OUT and GEMINI.parent == BENCH_ROOT, 'Unexpected Step 22 path')
    sys.addaudithook(guard_gt_only)
    eb = load_file(EB_SCRIPT, 'step22_h2b')
    prev = eb.load_previous()
    harness = prev.history_eval()
    gt, pred, archive = read_e04()
    raw, zero, validation = check_zero(prev, harness, gt, pred, archive)
    source_gt, source_pred, v3, source_inputs = prev.reconstruction()
    _, source_validation = prev.check_zero(harness, source_gt, source_pred, v3)
    np.testing.assert_array_equal(prev.KEYS, np.array([(r,f'S{i:02}',a) for j,r in enumerate(SOURCES)
                                                       for i in range(10*j+1,10*j+11) for a in ACTIONS]))
    clip_x = source_gt[:, :, 0, 0].mean(1).reshape(3, 10, 27)
    prior = pool_source_variance(clip_x)
    result, wrong = evaluate(eb, prev, harness, gt, pred, raw, source_gt, source_pred, prior)
    stats = tests_and_controls(prev, zero, result, wrong)
    s = dict(protocol=dict(setting=2, held_room=HELD, subjects=list(PEOPLE), target_frames=FRAMES.tolist(),
                           recording_keys=KEYS.tolist(), tensor_shape=list(SHAPE), cpu_only=True, timeout_seconds=TIMEOUT,
                           eligible_trials_per_subject=TRIAL_COUNTS, sign_assignments=1024, units='mm',
                           source_inputs=source_inputs, stage21_archive=str(ARCHIVE),
                           step21_prediction=str(STEP21/'predictions'/'ours_v2_E04.npz'),
                           wrong_room_basis='Each donor GT minus its own frozen LORO prediction, all E04 subjects scored'),
             zero_shot_validation=validation, source_zero_shot_validation=source_validation, source_variance=prior,
             zero_shot=zero, calibration=result, wrong_room=wrong, statistics=stats, elapsed_s=time.monotonic()-start)
    report = render(s)
    for path, text in [(OUT/'summary.json', json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False)+'\n'),
                       (OUT/'report.md', report)]:
        temp = path.with_suffix(path.suffix+'.tmp')
        require(path.resolve() == path and temp.resolve() == temp, f'Unsafe output {path}')
        temp.write_text(text, encoding='utf-8')
        os.replace(temp, path)
    print(report.split('### EB', 1)[0], flush=True)
    print('\n## 结论与检查' + report.split('## 结论与检查', 1)[1], flush=True)


if __name__ == '__main__':
    require(sys.argv[1:] == ['--worker'], 'Invoke without arguments to run tests and evaluation with timeouts.')
    run()
