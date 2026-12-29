"""Step 16b: label-oracle and source-only soft routing of static pose prototypes."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.ErrorAndDriftAudit import run_audit as audit
from my_method.SSMDecodeScreen import train_eval as shared

SEED = 42
DRAWS = 10_000
EXPECTED_BASELINE_MM = 115.357
TOLERANCE_MM = 0.05
FEATURE = 'amp_57_dyn_pack'
BASE = shared.BASE
OB, OA = 'oracle_binary_proto', 'oracle_action27_proto'
SB, SA = 'soft_binary_amp_dyn', 'soft_action27_amp_dyn'
RB, RA = 'random_binary_proto', 'random_action27_proto'
ARMS = (BASE, OB, OA, SB, SA, RB, RA)
PAIRS = ((OB, BASE), (OA, BASE), (SB, BASE), (SB, RB), (SA, BASE), (SA, RA))
ENDPOINTS = ('relative_mpjpe_mm', 'pa_mpjpe_mm')
GROUPS = ('overall', 'large_18', 'static_root_9', *shared.ROOMS)
ACTION_MAP = {a: i for i, a in enumerate(shared.ACTIONS)}
ROOM, PERSON, ACTION = np.asarray(shared.KEYS).T


def read_record(key):
    audit.step14.data.validate_key(key)
    return audit.read_record(key)


def static_prototypes(y_rel, action, fit):
    """Both the complete set and its class partitions contain fit recordings only."""
    y, labels = y_rel[fit], action[fit]
    if y.ndim != 4 or y.shape[1:] != (50, 16, 3) or not np.isfinite(y).all():
        raise ValueError('Expected finite fit poses with shape [N,50,16,3]')
    binary = (~np.isin(labels, shared.STATIC)).astype(int)

    def median(poses):
        if not len(poses):
            raise ValueError('Missing fit clips for a prototype')
        # Match Step 14, including the float32 storage of the 16-joint anchor.
        poses = shared.prepend_root(poses.reshape(len(poses), 50, 48))
        return shared.geometric_median(poses, tol=1e-6, max_iter=50)[1:].astype(np.float32)

    return {
        'global': median(y),
        'binary': np.stack([median(y[binary == i]) for i in range(2)]),
        'action': np.stack([median(y[labels == a]) for a in shared.ACTIONS]),
    }


def soft_blend(probability, prototypes):
    p = np.asarray(probability, dtype=np.float64)
    proto = np.asarray(prototypes, dtype=np.float64)
    if (p.ndim != 2 or proto.shape != (p.shape[1], 16, 3) or not np.isfinite(p).all()
            or not np.isfinite(proto).all() or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError('Expected row-normalized probabilities and ordered pose prototypes')
    return (p @ proto.reshape(len(proto), 48)).reshape(len(p), 16, 3)


def routing_permutation(n):
    if n < 2:
        raise ValueError('Probability permutation requires at least two recordings')
    perm = np.random.default_rng(SEED).permutation(n)
    if np.array_equal(perm, np.arange(n)):
        perm = np.roll(perm, 1)
    return perm


def route_probabilities(x, fit, select, held, source_labels, task):
    """source_labels is ordered by sorted source indices, with no held labels."""
    source = np.sort(np.r_[fit, select])
    sf, ss = np.searchsorted(source, fit), np.searchsorted(source, select)
    xs = x[source]
    tuned = audit.fit_classifier(xs, source_labels, sf, ss, task=task)
    z, mu, sigma = audit.zscore_fit(xs, np.arange(len(xs)))
    model = tuned['model'].fit(z, source_labels)
    want = np.arange(2 if task == 'binary' else len(shared.ACTIONS))
    if not np.array_equal(model.classes_, want):
        raise ValueError(f'Unexpected probability class order: {task}')
    prob = model.predict_proba((x[held]-mu)/sigma)
    return prob, dict(selected_C=tuned['selected_C'], select_grid=tuned['trials'],
                      source_mu=mu.tolist(), source_sigma=sigma.tolist(),
                      classes=model.classes_.tolist())


def build_fold(room, x, y):
    people = shared.split_fold(room)
    fit, select, held = (np.flatnonzero(np.isin(PERSON, people[k])) for k in ('fit', 'select', 'held'))
    if (tuple(map(len, (fit, select, held))) != (432, 108, 270)
            or len(np.unique(np.r_[fit, select, held])) != len(shared.KEYS)
            or not np.all(ROOM[held] == room) or np.any(ROOM[np.r_[fit, select]] == room)):
        raise ValueError(f'Invalid subject/fold split: {room}')
    proto = static_prototypes(y, ACTION, fit)
    source = np.sort(np.r_[fit, select])
    source_actions = ACTION[source]
    labels_b = (~np.isin(source_actions, shared.STATIC)).astype(int)
    labels_a = np.array([ACTION_MAP[a] for a in source_actions])
    pb, meta_b = route_probabilities(x, fit, select, held, labels_b, 'binary')
    pa, meta_a = route_probabilities(x, fit, select, held, labels_a, 'action')
    perm = routing_permutation(len(held))

    # Only the two diagnostic oracles see held action identities.
    held_actions = ACTION[held]
    oracle_b = (~np.isin(held_actions, shared.STATIC)).astype(int)
    oracle_a = np.array([ACTION_MAP[a] for a in held_actions])
    poses = {
        BASE: np.broadcast_to(proto['global'], (len(held), 16, 3)),
        OB: proto['binary'][oracle_b],
        OA: proto['action'][oracle_a],
        SB: soft_blend(pb, proto['binary']),
        SA: soft_blend(pa, proto['action']),
        RB: soft_blend(pb[perm], proto['binary']),
        RA: soft_blend(pa[perm], proto['action']),
    }
    return held, poses, dict(subjects=people, counts=dict(fit=len(fit), select=len(select),
                                                         source=len(source), held=len(held)),
                              prototypes={k: v.tolist() for k, v in proto.items()},
                              classifiers=dict(binary=meta_b, action=meta_a),
                              probability_permutation=perm.tolist())


def evaluate_static(poses, truth):
    pred = np.zeros_like(truth, dtype=np.float64)
    pred[..., :48] = poses.reshape(len(poses), 1, 48)
    stats = shared.summarize(pred, truth)
    # A broadcast pose has exactly zero temporal variation. Remove roundoff from
    # summing and re-centering repeated floating-point coordinates.
    if not np.allclose(stats['rel_dyn'], stats['rel_zero'], rtol=1e-12, atol=1e-12):
        raise ArithmeticError('Static predictions must not recover temporal dynamics')
    stats['rel_dyn'] = stats['rel_zero'].copy()
    return shared.report(stats)


def paired_tests(scores, *, pairs=PAIRS):
    people = sorted(scores[BASE]['by_subject'])
    if len(people) != 30:
        raise ValueError('Expected 30 paired held subjects')
    signs = np.random.default_rng(SEED).choice((-1., 1.), size=(DRAWS, len(people)))
    rows = []
    for arm, ref in pairs:
        for metric in ENDPOINTS:
            d = np.array([scores[arm]['by_subject'][s][metric] - scores[ref]['by_subject'][s][metric]
                          for s in people])
            mean = float(d.mean())
            extreme = np.count_nonzero(np.abs(signs @ d / len(d)) >= abs(mean) - 1e-12)
            rows.append(dict(arm=arm, reference=ref, metric=metric, subjects=len(d),
                             mean_delta_mm=mean, p=float((extreme + 1)/(DRAWS + 1)),
                             subject_deltas_mm=dict(zip(people, d.tolist()))))
    adjusted = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r['p'])):
        adjusted = max(adjusted, min(1., (len(rows)-rank)*row['p']))
        row['p_holm'] = adjusted
    return rows


def group(scores, name):
    return scores['by_room'][name] if name in shared.ROOMS else scores[name]


def write_readme(path, result, json_path):
    scores, tests = result['held'], result['paired_tests']
    mp = ENDPOINTS[0]
    rel = lambda arm, name='overall': group(scores[arm], name)[mp]
    base = rel(BASE)
    txt = ['# 第 16b 步｜跨房间静态原型路由', '',
           f'常数底线复现为 **{base:.4f} mm**，与 115.357 mm 的差值为 '
           f'**{abs(base-EXPECTED_BASELINE_MM):.4f} mm**。按真值二态路由为 '
           f'**{rel(OB):.3f} mm（{rel(OB)-base:+.3f}）**，按真值 27 类路由为 '
           f'**{rel(OA):.3f} mm（{rel(OA)-base:+.3f}）**。'
           '这是固定原型库下真动作标签的诊断结果，不是任意路由策略的数学上界。', '']
    for arm, random, label in ((SB, RB, '二态'), (SA, RA, '27 类')):
        n = sum(rel(arm, r) < rel(BASE, r) for r in shared.ROOMS)
        p_base = next(r['p_holm'] for r in tests if (r['arm'], r['reference'], r['metric']) == (arm, BASE, mp))
        p_rand = next(r['p_holm'] for r in tests if (r['arm'], r['reference'], r['metric']) == (arm, random, mp))
        stable = '三折均改善且校正后显著' if n == 3 and p_base < .05 else '未达到三折均改善且校正后显著的标准'
        txt.append(f'- **零标签{label}软路由**：{rel(arm):.3f} mm，较常数 {rel(arm)-base:+.3f} mm '
                   f'（{n}/3 折改善，Holm p={p_base:.4g}，{stable}）；较概率置换 '
                   f'{rel(arm)-rel(random):+.3f} mm（Holm p={p_rand:.4g}）。')
    txt += ['', '全部 7 臂每段录像 50 帧只输出一个相对姿态，根位移预测为零，录像动态恢复率均为 **0.000%**。'
            '路由结果只检验录像级静态姿态先验，不能说明逐帧运动是否可解码。', '',
            '## Held 结果', '',
            '每个单元格为相对 MPJPE / PA-MPJPE（mm，越低越好）。', '',
            '| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        cells = [' / '.join(f'{group(scores[arm], g)[m]:.3f}' for m in ENDPOINTS) for g in GROUPS]
        txt.append('| '+ ' | '.join([f'`{arm}`', *cells]) + ' |')
    txt += ['', '## 30 人配对检验', '',
            'Δ 为实验臂减对照，单位 mm。seed 42，10,000 次双侧符号翻转，12 项联合 Holm 校正。', '',
            '| 实验臂 | 对照 | 端点 | Δ (mm) | p | Holm p |', '|---|---|---|---:|---:|---:|']
    for r in tests:
        txt.append(f"| `{r['arm']}` | `{r['reference']}` | `{r['metric']}` | {r['mean_delta_mm']:+.3f} | "
                   f"{r['p']:.5f} | {r['p_holm']:.5f} |")
    txt += ['', '## 协议与复现', '',
            '只读 E01–E03 已有缓存，共 810 段。每折原型只用 fit 的 432 段真值；分类器在 fit 上训练候选 C，'
            '用 108 段 select 选参，再用 540 段 source 重拟合标准化和权重。held 的 270 段只用于推理与评分，'
            '真动作标签只用于 Oracle 和评估。置换在同一 held 房间内进行，保持完整概率向量的集合不变。', '',
            '从 `benchmark_research` 根目录执行（已有 JSON 时用 `--out` 指定新路径）：', '',
            '```powershell', '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"',
            '$env:OMP_NUM_THREADS="1"', 'python -B my_method/PrototypeRoutingProbe/test_probe.py',
            'python -B -u my_method/PrototypeRoutingProbe/run_probe.py', '```', '',
            f'完整分动作、分受试者结果及各折原型、选参：[{json_path.name}]({json_path.name})。', '']
    path.write_text('\n'.join(txt), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'prototype_routing_E01_E03.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh --out path')
    start = time.perf_counter()
    print('Reading the 810 allowlisted cache records', flush=True)
    feats, poses, roots = [], [], []
    for key in shared.KEYS:
        x, y, energy, root = read_record(key)
        feats.append(audit.feature_pack(x, energy)[FEATURE])
        poses.append(y)
        roots.append(root)
    x, y, root = map(np.stack, (feats, poses, roots))
    truth = np.concatenate((y.reshape(len(y), 50, 48), root), axis=-1)
    predictions = {a: np.full((len(y), 16, 3), np.nan) for a in ARMS}
    folds = {}
    for room in shared.ROOMS:
        held, fold_pose, folds[room] = build_fold(room, x, y)
        for arm in ARMS:
            predictions[arm][held] = fold_pose[arm]
        print(f'{room}: fitted source prototypes and routes; scored inputs ready for {len(held)} held clips', flush=True)
    scores = {arm: evaluate_static(pred, truth) for arm, pred in predictions.items()}
    observed = scores[BASE]['overall'][ENDPOINTS[0]]
    delta = abs(observed - EXPECTED_BASELINE_MM)
    if not delta < TOLERANCE_MM:
        raise ValueError(f'Constant baseline mismatch: {observed:.6f} vs {EXPECTED_BASELINE_MM:.3f} mm')
    result = dict(protocol=dict(rooms=shared.ROOMS, recordings=len(y), seed=SEED, feature=FEATURE,
                                c_values=audit.C_VALUES, binary_classes=['static_root_9', 'large_18'],
                                action_classes=shared.ACTIONS, select_scores=['binary balanced accuracy', 'action top-1'],
                                source_only_refit=True, nondeployable_arms=(OB, OA),
                                prototype_fit='432 fit clips only; Step 14 per-joint 3D geometric median',
                                reads_raw_mat=False, reads_e04=False, uses_env_lag4=False, uses_old_csi_cache=False,
                                tests=dict(draws=DRAWS, sidedness='two-sided', holm_family_size=len(PAIRS)*len(ENDPOINTS)),
                                baseline_check=dict(expected_mm=EXPECTED_BASELINE_MM, observed_mm=observed,
                                                    absolute_delta_mm=delta, tolerance_mm=TOLERANCE_MM)),
                  folds=folds, held=scores, paired_tests=paired_tests(scores),
                  elapsed_seconds=time.perf_counter()-start)
    shared.atomic_json(args.out, result)
    report_path = HERE/'README.md' if args.out.resolve() == HERE/'prototype_routing_E01_E03.json' else args.out.with_suffix('.md')
    write_readme(report_path, result, args.out)
    print(f'Saved {args.out}: baseline {observed:.6f} mm ({result["elapsed_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
