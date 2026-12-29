"""Step 18a: source-only cross-room calibration of static pose routers."""
import argparse
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.PrototypeRoutingProbe import run_probe as prior

shared = prior.shared
ROOM, PERSON, ACTION = prior.ROOM, prior.PERSON, prior.ACTION
KEYS = tuple(shared.KEYS)
ALLOWED = frozenset(KEYS)
SEED = 42
DIMS = (54, 25, 26, 105)
C_GRID = (.003, .01, .03, .1, .3, 1.)
WD_GRID = (.001, .01, .05, .1, .3, 1.)
T_GRID = (.5, 1., 2., 3.)
G_GRID = (0., .2, .4, .6, .8, 1.)
BASE, CF, CE, GS, GR, PERM, ORACLE = (
    prior.BASE, 'ce_inner_loro_fixed', 'ce_inner_loro_entropy', 'geo_router_source_norm',
    'geo_router_room_norm', 'geo_router_room_norm_perm', prior.OA)
ARMS = (BASE, CF, CE, GS, GR, PERM, ORACLE)
PAIRS = ((CE, BASE), (GS, BASE), (GR, BASE), (GR, PERM), (GR, GS))
MATCHED = 'ce_select_fixed_matched_grid'
OUTPUT = HERE / 'geo_routing_E01_E03.json'
CACHE = HERE.parent / 'TimeFreqProtoProbe' / 'tf_features_E01_E03.npz'
OPTIMIZER = dict(lr=1., max_iter=180, max_eval=240, tolerance_grad=1e-8,
                 tolerance_change=1e-11, history_size=20, line_search_fn='strong_wolfe')


def read_record(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Outside E01–E03 allowlist: {key}')
    return prior.read_record(key)


def load_data():
    if CACHE.resolve() != CACHE:
        raise ValueError('Redirected time-frequency cache')
    with np.load(CACHE, allow_pickle=False) as z:
        if (z['version'].item() != 'timefreq-v1' or not np.array_equal(z['keys'], KEYS)
                or not np.array_equal(z['dims'], DIMS) or z['done'].dtype != bool
                or z['done'].shape != (len(KEYS),) or not z['done'].all()):
            raise ValueError('Incompatible or incomplete Step 17 feature cache')
        x = z['features'].astype(np.float64)
    if x.shape != (len(KEYS), DIMS[-1]) or not np.isfinite(x).all():
        raise ValueError('Invalid Step 17 feature values')
    records = [read_record(k) for k in KEYS]
    return x, np.stack([r[1] for r in records]), np.stack([r[3] for r in records])


def feature_scale(x):
    return x.mean(0), x.std(0).clip(min=1e-6)


def room_zscore(x, rooms):
    """Only unlabeled features from the same room contribute to each row."""
    z = np.empty_like(x, dtype=np.float64)
    scales = {}
    for r in np.unique(rooms):
        mask = rooms == r
        mu, sigma = feature_scale(x[mask])
        z[mask] = (x[mask] - mu) / sigma
        scales[str(r)] = dict(mu=mu.tolist(), sigma=sigma.tolist())
    return z, scales


def normalize_inputs(x, rooms, xv, rooms_v, norm):
    if norm == 'room_norm':
        z, scales = room_zscore(x, rooms)
        zv, scales_v = room_zscore(xv, rooms_v)
        return z, zv, dict(train=scales, inference=scales_v)
    if norm != 'source_norm':
        raise ValueError(norm)
    mu, sigma = feature_scale(x)
    return (x - mu) / sigma, (xv - mu) / sigma, dict(train=dict(mu=mu.tolist(), sigma=sigma.tolist()))


def entropy_gate(p, gamma0):
    h = -(p * np.log(p + 1e-12)).sum(1)
    conf = np.clip(1 - h / np.log(p.shape[1]), 0., 1.)
    # Numerical endpoints: the specified logarithm epsilon leaves a small positive
    # value for a perfectly uniform probability vector.
    conf[np.ptp(p, axis=1) == 0.] = 0.
    return conf, gamma0 * conf


def apply_gate(p, gamma, proto):
    g = gamma[:, None, None]
    return (1 - g) * proto['global'] + g * prior.soft_blend(p, proto['action'])


def route(logits, temperature, gamma0, gated):
    p = softmax(logits / temperature, axis=1)
    _, gamma = entropy_gate(p, gamma0)
    return p, gamma if gated else np.full(len(p), gamma0)


def pose_error(pose, y):
    return np.linalg.norm(pose[:, None] - y, axis=-1).sum() * (1000 / (len(y) * 50 * 17))


def geometry_loss(mix, y):
    # Root error is identically zero; divide by 17 joints, not 16.
    return torch.linalg.vector_norm(mix[:, None] - y, dim=-1).mean() * (16 / 17)


def fit_geo_router(z, y, proto, wd, *, options=None):
    """Float64 CPU full-batch L-BFGS, parameter penalty excludes the bias."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        head = torch.nn.Linear(DIMS[-1], len(shared.ACTIONS), dtype=torch.float64)
    # Bias logits have a common additive gauge; zero is the deterministic start.
    torch.nn.init.zeros_(head.bias)
    xt, yt, bank = [torch.as_tensor(v, dtype=torch.float64) for v in (z, y, proto.reshape(27, 48))]
    opt = torch.optim.LBFGS(head.parameters(), **(OPTIMIZER | (options or {})))

    def closure():
        opt.zero_grad()
        mix = (head(xt).softmax(1) @ bank).reshape(-1, 16, 3)
        loss = geometry_loss(mix, yt) + wd * head.weight.square().sum()
        loss.backward()
        return loss

    initial = float(closure().detach())
    opt.step(closure)
    final = float(closure().detach())
    state = opt.state[head.weight]
    grad = max(float(q.grad.abs().max()) for q in head.parameters())
    if not np.isfinite([initial, final, grad]).all() or final > initial + 1e-10:
        raise ArithmeticError('Nonfinite or increasing geometry objective')
    return head.weight.detach().numpy().copy(), head.bias.detach().numpy().copy(), dict(
        initial_loss=initial, final_loss=final, iterations=state['n_iter'],
        evaluations=state['func_evals'], gradient_inf=grad)


def fit_router(family, z, y, actions, proto, strength, options=None):
    if family == 'geo':
        return fit_geo_router(z, y, proto['action'], strength, options=options)
    labels = np.array([prior.ACTION_MAP[a] for a in actions])
    clf = LogisticRegression(C=strength, solver='lbfgs', max_iter=1000, random_state=SEED).fit(z, labels)
    if not np.array_equal(clf.classes_, np.arange(len(shared.ACTIONS))):
        raise ValueError('Calibration requires all 27 actions')
    return clf.coef_, clf.intercept_, dict(iterations=int(clf.n_iter_.max()))


def calibrate(x, y, actions, rooms, splits, norm, family, gates, *,
              grid=None, options=None):
    strengths, temps, gammas = grid or (WD_GRID if family == 'geo' else C_GRID, T_GRID, G_GRID)
    field = 'wd' if family == 'geo' else 'C'
    rows = {g: {(s, t, a): [] for s, t, a in product(strengths, temps, gammas)} for g in gates}
    training = []
    for train, val in splits:
        if not len(train) or not len(val) or np.intersect1d(train, val).size:
            raise ValueError('Calibration train and validation must be nonempty and disjoint')
        proto = prior.static_prototypes(y, actions, train)
        z, zv, _ = normalize_inputs(x[train], rooms[train], x[val], rooms[val], norm)
        detail = dict(train_rooms=np.unique(rooms[train]).tolist(), val_rooms=np.unique(rooms[val]).tolist(),
                      train_n=len(train), val_n=len(val), fits=[])
        for strength in strengths:
            w, b, meta = fit_router(family, z, y[train], actions[train], proto, strength, options)
            detail['fits'].append({field: strength, **meta})
            logits = zv @ w.T + b
            for temperature in temps:
                p = softmax(logits / temperature, axis=1)
                mix = prior.soft_blend(p, proto['action'])
                diff = mix - proto['global']
                conf, _ = entropy_gate(p, 1.)
                vals = y[val].astype(np.float64)
                for gated, gamma0 in product(gates, gammas):
                    g = gamma0 * conf[:, None, None] if gated else gamma0
                    pose = proto['global'] + g * diff
                    rows[gated][strength, temperature, gamma0].append(pose_error(pose, vals))
        training.append(detail)
    results = {}
    weights = [len(va) for _, va in splits]
    for gated in gates:
        trials = [{field: s, 'T': t, 'gamma0': g, 'split_mpjpe_mm': e,
                   'mean_mpjpe_mm': float(np.average(e, weights=weights))}
                  for (s, t, g), e in rows[gated].items()]
        # Tie-break only: lower gamma, then strength and temperature in grid order.
        chosen = min(trials, key=lambda r: (round(r['mean_mpjpe_mm'], 10), r['gamma0'], r[field], r['T']))
        results[gated] = dict(selected=chosen, grid=trials, calibration_fits=training)
    return results


def source_router(x, y, actions, rooms, source, xh, room_h, proto, norm, family, gates,
                  *, select_split=None, grid=None, options=None):
    """Slice off held labels and features before calibration and supervised fitting."""
    xs, ys, acts, rs = x[source], y[source], actions[source], rooms[source]
    if select_split is None:
        a, b = [np.flatnonzero(rs == r) for r in np.unique(rs)]
        splits = ((a, b), (b, a))
    else:
        splits = (tuple(np.searchsorted(source, ids) for ids in select_split),)
    cal = calibrate(xs, ys, acts, rs, splits, norm, family, gates, grid=grid, options=options)
    z, zh, scales = normalize_inputs(xs, rs, xh, room_h, norm)
    field = 'wd' if family == 'geo' else 'C'
    for result in cal.values():
        chosen = result['selected']
        w, b, meta = fit_router(family, z, ys, acts, proto, chosen[field], options)
        result.update(weight=w, bias=b, logits=zh @ w.T + b, final_fit=meta, scaling=scales)
    return cal


def score_actions(logits, truth):
    order = np.argsort(logits, axis=1)[:, ::-1]
    return dict(top1=float(np.mean(order[:, 0] == truth)),
                top5=float(np.mean(np.any(order[:, :5] == truth[:, None], axis=1))))


def run(x, y, root):
    pred = {arm: np.full((len(KEYS), 16, 3), np.nan) for arm in (*ARMS, MATCHED)}
    folds = {}
    for room in shared.ROOMS:
        started = time.perf_counter()
        subjects = shared.split_fold(room)
        fit, select, held = [np.flatnonzero(np.isin(PERSON, subjects[k])) for k in ('fit', 'select', 'held')]
        source = np.sort(np.r_[fit, select])
        if (tuple(map(len, (fit, select, held))) != (432, 108, 270)
                or len(np.unique(np.r_[source, held])) != len(KEYS)
                or not np.all(ROOM[held] == room) or np.any(ROOM[source] == room)):
            raise ValueError(f'Invalid split: {room}')
        proto = prior.static_prototypes(y, ACTION, fit)
        run_router = lambda norm, family, gates, **kw: source_router(
            x, y, ACTION, ROOM, source, x[held], ROOM[held], proto, norm, family, gates, **kw)
        print(f'{room} / CE calibration', flush=True)
        fixed_and_entropy = run_router('source_norm', 'ce', (False, True))
        ce_room = run_router('room_norm', 'ce', (False,))[False]
        matched = run_router('source_norm', 'ce', (False,), select_split=(fit, select))[False]
        print(f'{room} / geometry calibration', flush=True)
        gs = run_router('source_norm', 'geo', (True,))[True]
        gr = run_router('room_norm', 'geo', (True,))[True]
        configs = {CF: (fixed_and_entropy[False], False), CE: (fixed_and_entropy[True], True),
                   GS: (gs, True), GR: (gr, True), MATCHED: (matched, False)}
        meta = {}
        for name, (model, gated) in configs.items():
            params = model['selected']
            p, gamma = route(model['logits'], params['T'], params['gamma0'], gated)
            pred[name][held] = apply_gate(p, gamma, proto)
            meta[name] = {k: v for k, v in model.items() if k not in ('weight', 'bias', 'logits')}
            meta[name]['mean_held_gamma'] = float(gamma.mean())
            if name == GR:
                perm = prior.routing_permutation(len(held))
                pred[PERM][held] = apply_gate(p[perm], gamma[perm], proto)
        labels = np.array([prior.ACTION_MAP[a] for a in ACTION[held]])
        pred[BASE][held] = proto['global']
        pred[ORACLE][held] = proto['action'][labels]
        diag = {}
        for name, model in (('source_norm', fixed_and_entropy[False]), ('room_norm', ce_room)):
            diag[name] = score_actions(model['logits'], labels)
            if name == 'source_norm':
                scale = model['scaling']['train']
                z_all = (x - scale['mu']) / scale['sigma']
            else:
                z_all, _ = room_zscore(x, ROOM)
            diag[name].update(room_fisher_ratio=prior.audit.fisher_room_ratio(z_all, ROOM),
                              selected=model['selected'])
        meta['room_norm_ce_diagnostic'] = {k: v for k, v in ce_room.items() if k not in ('weight', 'bias', 'logits')}
        folds[room] = dict(subjects=subjects, counts=dict(fit=len(fit), select=len(select), source=len(source), held=len(held)),
                           prototypes={k: v.tolist() for k, v in proto.items()}, routers=meta,
                           classification=diag, held_permutation=perm.tolist())
        print(f'{room} / complete ({time.perf_counter()-started:.1f}s)', flush=True)
    truth = np.concatenate((y.reshape(len(KEYS), 50, 48), root), axis=-1)
    scores = {a: prior.evaluate_static(pred[a], truth) for a in pred}
    checks = {}
    for a, expected in ((BASE, 115.357), (ORACLE, 81.095)):
        actual = scores[a]['overall']['relative_mpjpe_mm']
        delta = abs(actual - expected)
        if delta >= .05:
            raise ArithmeticError(f'{a}: expected {expected}, obtained {actual}')
        checks[a] = dict(expected_mm=expected, actual_mm=actual, abs_delta_mm=delta, tolerance_mm=.05)
    diag = {n: {k: float(np.mean([f['classification'][n][k] for f in folds.values()]))
                for k in ('top1', 'top5', 'room_fisher_ratio')} for n in ('source_norm', 'room_norm')}
    return dict(protocol=dict(rooms=shared.ROOMS, recordings=len(KEYS), seed=SEED, features='timefreq-v1 / tf_dyn_full (105)',
                              cache=str(CACHE.relative_to(HERE.parents[1])), params=105*27+27,
                              optimizer=dict(name='PyTorch CPU float64 full-batch L-BFGS', **OPTIMIZER),
                              calibrate_by='pooled source validation relative MPJPE',
                              room_norm='transductive per-room z-score of unlabeled features',
                              stats=dict(draws=prior.DRAWS, subjects=30, two_sided=True, correction='joint Holm, 10 tests')),
                checks=checks, folds=folds, classification_summary=diag,
                step17_reference=dict(top1=.2321, top5=.6481, room_fisher_ratio=.0599, fixed_mpjpe_mm=113.899),
                held={a: scores[a] for a in ARMS}, matched_select_control=scores[MATCHED],
                paired_tests=prior.paired_tests(scores, pairs=PAIRS))


def write_readme(result, path):
    scores = result['held']
    mp, pa = prior.ENDPOINTS

    def rel(arm, group='overall'):
        return prior.group(scores[arm], group)[mp]

    def p_holm(arm, reference):
        return next(row['p_holm'] for row in result['paired_tests']
                    if (row['arm'], row['reference'], row['metric']) == (arm, reference, mp))

    lines = ['# 第 18a 步｜几何感知原型路由', '',
             f'常数 **{rel(BASE):.3f} mm**；按真动作选择源域原型的 Oracle **{rel(ORACLE):.3f} mm**'
             f'（{rel(ORACLE)-rel(BASE):+.3f} mm）。两个复现误差均小于 0.05 mm。Oracle 只用于诊断固定原型库。', '']
    matched = result['matched_select_control']['overall'][mp]
    lines += [f'- **Inner-LORO**：固定收缩 CE 为 {rel(CF):.3f} mm；同一搜索网格改用源域内跨人 select 为 '
              f'{matched:.3f} mm，差 {rel(CF)-matched:+.3f} mm。第 17 步原报告为 '
              '113.899 mm，其温度与收缩网格不同，单列作为历史参照。',
              f'- **熵门控**：在各自校准后，CE 熵门控相对固定门控 {rel(CE)-rel(CF):+.3f} mm。',
              f'- **几何感知训练**：保持 `source_norm` 与熵门控，相对 CE {rel(GS)-rel(CE):+.3f} mm。',
              f'- **房间对齐**：几何路由 `room_norm` 相对 `source_norm` {rel(GR)-rel(GS):+.3f} mm'
              f'（Holm p={p_holm(GR, GS):.4g}）；相对联合置换 {rel(GR)-rel(PERM):+.3f} mm'
              f'（Holm p={p_holm(GR, PERM):.4g}）。']
    for arm in (CE, GS, GR):
        improved = sum(rel(arm, r) < rel(BASE, r) for r in shared.ROOMS)
        significant = rel(arm) < rel(BASE) and p_holm(arm, BASE) < .05
        verdict = '达到校正后显著下降' if significant else '未达到校正后显著下降'
        lines.append(f'- `{arm}`：{rel(arm):.3f} mm，较常数 {rel(arm)-rel(BASE):+.3f} mm，'
                     f'{improved}/3 折改善，Holm p={p_holm(arm, BASE):.4g}，{verdict}。')
    lines += ['', '训练原型由内层训练房构建；最终原型严格使用外层 fit 的 432 段，路由权重用全部 540 段源域录像重拟合。'
              '`source_norm` 使用路由器相应训练集的统计量；`room_norm` 在每个房间分别用该房间全部无标签录像标准化，属于传导式设置，'
              '要求推理时能取得目标房间录像集合。每段只广播一份相对姿态，时序动态恢复率为 0，不评估绝对位置改进。',
              '', '## 27 类跨房间分类', '',
              '| Held | 源域 Top-1 / Top-5 | 房间 Top-1 / Top-5 | 源域 Fisher | 房间 Fisher |',
              '|---|---:|---:|---:|---:|']
    diag = {r: f['classification'] for r, f in result['folds'].items()}
    diag['三折等权'] = result['classification_summary']
    for r, row in diag.items():
        a, b = row['source_norm'], row['room_norm']
        lines.append(f'| {r} | {a["top1"]:.2%} / {a["top5"]:.2%} | {b["top1"]:.2%} / {b["top5"]:.2%} | '
                     f'{a["room_fisher_ratio"]:.4g} | {b["room_fisher_ratio"]:.4g} |')
    lines += ['| 第 17 步历史参照 | 23.21% / 64.81% | — | 0.0599 | — |', '',
              '本步诊断用各标准化口径的 CE 线性头，C 由对应的固定收缩 Inner-LORO 姿态目标选定；第 17 步分类诊断用 '
              'select 准确率选 C。Fisher 比只衡量房间均值差；逐房中心化会按构造消去该差异，不证明分类或姿态已对齐。',
              '', '## 七臂 Held 结果', '', '每格为相对 MPJPE / PA-MPJPE（mm）。', '',
              '| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        groups = [prior.group(scores[arm], g) for g in prior.GROUPS]
        lines.append(f'| `{arm}` | ' + ' | '.join(f'{g[mp]:.3f} / {g[pa]:.3f}' for g in groups) + ' |')
    lines += ['', '## 每折校准', '',
              '| Held | 路由器 | C 或 wd | T | gamma0 | 内层 MPJPE (mm) | Held 平均 gamma |',
              '|---|---|---:|---:|---:|---:|---:|']
    for r, fold in result['folds'].items():
        for arm, row in fold['routers'].items():
            s = row['selected']
            gate = f'{row["mean_held_gamma"]:.4f}' if 'mean_held_gamma' in row else '—'
            lines.append(f'| {r} | `{arm}` | {s.get("C", s.get("wd")):g} | {s["T"]:g} | {s["gamma0"]:g} | '
                         f'{s["mean_mpjpe_mm"]:.3f} | {gate} |')
    lines += ['', '`ce_select_fixed_matched_grid` 是独立校准对照，只有该行使用 fit → select。置换同时重排概率向量和逐样本 '
              'gamma，保持二者配对。PyTorch 线性头有 2,862 个参数；L-BFGS 的损失、迭代数和梯度记录在 JSON 中。',
              '', '## 30 人配对检验', '', '差值为实验臂减参照，负数有利。10,000 次双侧符号翻转，10 项联合 Holm 校正。', '',
              '| 实验臂 | 参照 | 指标 | 差值 (mm) | p | Holm p |', '|---|---|---|---:|---:|---:|']
    for row in result['paired_tests']:
        lines.append(f'| `{row["arm"]}` | `{row["reference"]}` | {row["metric"]} | '
                     f'{row["mean_delta_mm"]:+.3f} | {row["p"]:.4g} | {row["p_holm"]:.4g} |')
    lines += ['', '## 复现', '', '```powershell', '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"',
              '$env:OMP_NUM_THREADS="1"', 'python -B my_method/GeoRoutingProbe/test_probe.py',
              'python -B -u my_method/GeoRoutingProbe/run_probe.py --device cpu', '```', '',
              '结果：[geo_routing_E01_E03.json](geo_routing_E01_E03.json)。', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu', choices=('cpu',))
    p.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    result = run(*load_data())
    result['elapsed_seconds'] = time.perf_counter() - started
    shared.atomic_json(OUTPUT, result)
    write_readme(result, HERE / "README.md")
    print(f'Saved {OUTPUT} in {result["elapsed_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
