"""Extract recording-local time-frequency features and screen static pose routing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import fft, special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.PrototypeRoutingProbe import run_probe as prior
from my_method.DopplerPhysicalAudit import audit as raw

audit, shared = prior.audit, prior.shared
KEYS = shared.KEYS
ROOM, PERSON, ACTION = prior.ROOM, prior.PERSON, prior.ACTION
C_GRID = (.003, .01, .03, .1, .3, 1.)
T_GRID = (.5, 1., 2., 3., 5., 8.)
G_GRID = (0., .1, .2, .3, .5, .7, 1.)
BANDS = np.geomspace(.1, 50., 13)
DIMS = dict(doppler_sym_psd=54, amp_env_temporal=25, temporal_rhythm=26)
DIMS['tf_dyn_full'] = sum(DIMS.values())
VERSION = 'timefreq-v1'
BASE, ORACLE = prior.BASE, prior.OA
BINARY, ACTION_RAW, SHRINK, PERM = ('tf_binary_soft', 'tf_action27_raw', 'tf_action27_shrink', 'tf_action27_shrink_perm')
ARMS = (BASE, BINARY, ACTION_RAW, SHRINK, PERM, ORACLE)
PAIRS = ((BINARY, BASE), (ACTION_RAW, BASE), (SHRINK, BASE), (SHRINK, PERM), (SHRINK, ACTION_RAW))
Y_ACTION = np.array([prior.ACTION_MAP[a] for a in ACTION])
Y_BINARY = (~np.isin(ACTION, shared.STATIC)).astype(int)


def raw_read(root, key):
    """Use the Step 4 MAT reader and channel cleanup without its GT read."""
    audit.step14.data.validate_key(key)
    paths = audit.step14.tta
    folder = paths.checked_path(root, key, 'wifi-csi')
    a = np.empty((3, 114, raw.PACKETS), dtype=np.float32)
    h = np.empty(a.shape, dtype=np.complex64)
    c = np.empty_like(h)
    for t in range(raw.FRAMES):
        path = folder / f'frame{t+1:03d}.mat'
        if paths.allowed_path(path.resolve()) != path:
            raise ValueError(f'Redirected frame: {path}')
        mat = raw.io.loadmat(path, variable_names=('CSIamp', 'CSIphase'))
        phase = np.asarray(mat['CSIphase'], dtype=np.float32)
        valid_phase = np.isfinite(phase)
        phase = np.where(valid_phase, phase, 0.)  # missing phase has no complex observation
        amp, conj = raw.frame_signals(mat['CSIamp'], phase)
        slice_ = slice(t*raw.PER_FRAME, (t+1)*raw.PER_FRAME)
        a[..., slice_] = amp
        h[..., slice_] = np.where(valid_phase, amp*np.exp(np.complex64(1j)*phase), 0.)
        c[..., slice_] = np.stack([np.where(valid_phase[i] & valid_phase[j], z, 0.)
                                   for (i, j), z in zip(raw.PAIRS, conj)])
    return a, h, c


def folded_doppler(signal, fs=100.):
    x = np.asarray(signal, dtype=np.complex128)
    x = x.reshape(-1, x.shape[-1]); n = x.shape[-1]
    w = np.hanning(n)
    s = fft.fft((x-x.mean(-1, keepdims=True))*w, axis=-1, workers=1)
    k = np.arange(1, n//2+1)
    f = k*(fs/n)
    power = (np.abs(s[:, k])**2 + np.abs(s[:, -k])**2)/(n*np.dot(w, w))
    if n % 2 == 0:
        power[:, -1] *= .5  # Nyquist occurs just once
    band = np.stack([power[:, (f >= lo) & (f < hi if idx < 11 else f <= hi)].sum(-1)
                     for idx, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:]))], axis=-1)
    avg = power.mean(0)
    in_band = (f >= .1) & (f <= 50.)
    total = avg[in_band].sum()
    center = np.dot(f[in_band], avg[in_band])/total if total > 0 else 0.
    width = np.sqrt(np.dot((f[in_band]-center)**2, avg[in_band])/total) if total > 0 else 0.
    ratio = avg[(f > 2.) & (f <= 50.)].sum() / (avg[(f >= .2) & (f <= 2.)].sum()+1e-12)
    return np.r_[np.log1p(band.mean(0)), np.log1p(band.std(0)), center, width, np.log1p(ratio)]


def envelope_rhythm(amp):
    x = np.asarray(amp, dtype=np.float64).reshape(-1, raw.PACKETS)
    x = x - x.mean(-1, keepdims=True)
    e = np.mean(x*x, axis=0).reshape(raw.FRAMES, raw.PER_FRAME).mean(-1)
    log_e = np.log1p(e)
    segments = [v for s in np.array_split(log_e, 5) for v in (s.mean(), s.std(), s.max())]
    q = np.quantile(log_e, [.1, .5, .9]); std = log_e.std()
    kurtosis = float(stats.kurtosis(log_e)) if std > 1e-12 else 0.
    first, second = (np.sqrt(np.mean(np.diff(e, n=n)**2)) for n in (1, 2))
    envelope = np.r_[segments, log_e.mean(), std, q, kurtosis, q[2]-q[0],
                     np.log1p(first), np.log1p(second), second/(first+1e-12)]
    ec = e-e.mean()
    power = np.dot(ec, ec)
    ac = np.array([np.dot(ec[:-k], ec[k:])/power if power > 0 else 0. for k in range(1, 21)])
    peak = int(ac.argmax())
    gram = x @ x.T
    energy = np.diag(gram); total = energy.sum()
    positive = energy[energy > 0]
    p = positive/total if total > 0 else positive
    entropy = -np.dot(p, np.log(p))/np.log(len(energy)) if len(p) else 0.
    pca = np.linalg.eigvalsh(gram)[-3:][::-1].clip(min=0)/total if total > 0 else np.zeros(3)
    return envelope, np.r_[ac, ac[peak], peak+1 if power > 0 else 0, entropy, pca]


def extract(root, key):
    a, h, c = raw_read(root, key)
    env, rhythm = envelope_rhythm(a)
    row = np.r_[folded_doppler(h), folded_doppler(c), env, rhythm]
    if row.shape != (DIMS['tf_dyn_full'],) or not np.isfinite(row).all():
        raise ValueError(f'Invalid features: {key}')
    return row


def save_cache(path, features, done, root):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, version=VERSION, keys=np.asarray(KEYS), features=features, done=done,
                            raw_root=str(root), dims=list(DIMS.values()))
    tmp.replace(path)


def feature_cache(path, root, workers):
    expected = (len(KEYS), DIMS['tf_dyn_full'])
    partial = path.with_suffix('.partial.npz')
    for candidate in (path, partial):
        if not candidate.exists():
            continue
        with np.load(candidate, allow_pickle=False) as z:
            if z['version'].item() != VERSION or not np.array_equal(z['keys'], KEYS) or not np.array_equal(z['dims'], list(DIMS.values())) or z['raw_root'].item() != str(root):
                raise ValueError(f'Cache metadata mismatch: {candidate}')
            features, done = z['features'], z['done']
        if features.shape != expected or done.shape != (len(KEYS),) or done.dtype != np.bool_ or not np.isfinite(features[done]).all():
            raise ValueError(f'Invalid cache: {candidate}')
        if candidate == path:
            if not done.all():
                raise ValueError('Incomplete final cache')
            print(f'Using complete feature cache: {path}', flush=True)
            return features
        break
    else:
        features, done = np.zeros(expected), np.zeros(len(KEYS), dtype=bool)
    start = time.perf_counter(); pending = np.flatnonzero(~done)
    print(f'Extracting {len(pending)} recordings with {workers} workers', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(pending), 27):
            batch = pending[offset:offset+27]
            for i, row in zip(batch, pool.map(lambda j: extract(root, KEYS[j]), batch)):
                features[i], done[i] = row, True
            save_cache(partial, features, done, root)
            print(f'{done.sum()}/{len(KEYS)} feature rows ({time.perf_counter()-start:.1f}s)', flush=True)
    if not done.all():
        raise ValueError('Feature extraction did not finish')
    partial.replace(path)
    return features


def split_features(full):
    out = {}; offset = 0
    for name, n in DIMS.items():
        if name == 'tf_dyn_full':
            out[name] = full
        else:
            out[name] = full[:, offset:offset+n]; offset += n
    return out


def shrink_pose(logits, prototypes, temperature, gamma):
    if temperature <= 0 or not 0 <= gamma <= 1:
        raise ValueError('Invalid temperature or shrinkage')
    p = special.softmax(logits/temperature, axis=-1)
    return (1-gamma)*prototypes['global'] + gamma*prior.soft_blend(p, prototypes['action'])


def select_calibration(x, y, actions, fit, select, prototypes=None):
    """Fit candidates and fit-only prototypes, select on independent recordings."""
    if np.intersect1d(fit, select).size:
        raise ValueError('Calibration fit and select overlap')
    source = np.sort(np.r_[fit, select]); labels = np.array([prior.ACTION_MAP[a] for a in actions[source]])
    xs = x[source]; fi, si = np.searchsorted(source, fit), np.searchsorted(source, select)
    z, _, _ = audit.zscore_fit(xs, fi)
    proto = prior.static_prototypes(y, actions, fit) if prototypes is None else prototypes
    val = y[select].astype(np.float64)
    grid = []
    for c in C_GRID:
        model = LogisticRegression(C=c, solver='lbfgs', max_iter=1000, random_state=42).fit(z[fi], labels[fi])
        if not np.array_equal(model.classes_, np.arange(len(shared.ACTIONS))):
            raise ValueError('Calibration requires all actions')
        logits = model.decision_function(z[si])
        for t in T_GRID:
            for g in G_GRID:
                pose = shrink_pose(logits, proto, t, g)
                error = np.linalg.norm(pose[:, None]-val, axis=-1).mean()*(16/17)*1000
                grid.append(dict(C=c, T=t, gamma=g, select_relative_mpjpe_mm=float(error)))
    chosen = min(grid, key=lambda r: (r['select_relative_mpjpe_mm'], r['gamma'], r['C'], r['T']))
    zs, mu, sigma = audit.zscore_fit(xs, np.arange(len(xs)))
    model = LogisticRegression(C=chosen['C'], solver='lbfgs', max_iter=1000, random_state=42).fit(zs, labels)
    return chosen, grid, model, mu, sigma


def classification(x, fit, select, held):
    source = np.sort(np.r_[fit, select]); xs = x[source]
    fi, si = np.searchsorted(source, fit), np.searchsorted(source, select)
    z, mu, sigma = audit.zscore_fit(xs, np.arange(len(source))); zh = (x[held]-mu)/sigma
    result, fitted = {}, {}
    for task, labels in (('action', Y_ACTION), ('binary', Y_BINARY)):
        tuned = audit.fit_classifier(xs, labels[source], fi, si, c_values=C_GRID, task=task)
        model = tuned['model'].fit(z, labels[source]); prob = model.predict_proba(zh)
        expected = np.arange(27 if task == 'action' else 2)
        if not np.array_equal(model.classes_, expected):
            raise ValueError(f'Unexpected probability columns for {task}')
        row = dict(selected_C=tuned['selected_C'], select_grid=tuned['trials'])
        if task == 'action':
            top = np.argsort(prob, axis=1)[:, -5:]
            row.update(top1=float(accuracy_score(labels[held], model.predict(zh))),
                       top5=float(np.any(top == labels[held, None], axis=1).mean()))
        else:
            row.update(auroc=float(roc_auc_score(labels[held], prob[:, 1])),
                       balanced_accuracy=float(balanced_accuracy_score(labels[held], model.predict(zh))))
        result[task], fitted[task] = row, prob
    result['room_fisher_ratio'] = audit.fisher_room_ratio((x-mu)/sigma, ROOM)
    return result, fitted


def run(features, y, root):
    folds = {}; blocks = split_features(features)
    predicted = {arm: np.full((len(KEYS), 16, 3), np.nan) for arm in ARMS}
    for room in shared.ROOMS:
        subjects = shared.split_fold(room)
        fit, select, held = (np.flatnonzero(np.isin(PERSON, subjects[k])) for k in ('fit', 'select', 'held'))
        if (tuple(map(len, (fit, select, held))) != (432, 108, 270)
                or len(np.unique(np.r_[fit, select, held])) != len(KEYS)
                or not np.all(ROOM[held] == room) or np.any(ROOM[np.r_[fit, select]] == room)):
            raise ValueError(f'Invalid split: {room}')
        proto = prior.static_prototypes(y, ACTION, fit)
        diag = {}; probs = None
        for name, block in blocks.items():
            diag[name], fitted = classification(block, fit, select, held)
            if name == 'tf_dyn_full':
                probs = fitted
        chosen, grid, model, mu, sigma = select_calibration(features, y, ACTION, fit, select, proto)
        logits = model.decision_function((features[held]-mu)/sigma)
        perm = prior.routing_permutation(len(held))
        outputs = {BASE: proto['global'], BINARY: prior.soft_blend(probs['binary'], proto['binary']),
                   ACTION_RAW: prior.soft_blend(probs['action'], proto['action']),
                   SHRINK: shrink_pose(logits, proto, chosen['T'], chosen['gamma']),
                   PERM: shrink_pose(logits[perm], proto, chosen['T'], chosen['gamma']),
                   ORACLE: proto['action'][Y_ACTION[held]]}
        for arm, pose in outputs.items():
            predicted[arm][held] = pose
        folds[room] = dict(subjects=subjects, counts=dict(fit=432, select=108, source=540, held=270),
                           classification=diag, selected=chosen, calibration_grid=grid,
                           prototypes={k:v.tolist() for k,v in proto.items()})
        print(f'{room}: calibrated C={chosen["C"]}, T={chosen["T"]}, gamma={chosen["gamma"]}', flush=True)
    truth = np.concatenate((y.reshape(len(y), 50, 48), root), axis=-1)
    scores = {k: prior.evaluate_static(v, truth) for k,v in predicted.items()}
    checks = {}
    for arm, expected in ((BASE, 115.357), (ORACLE, 81.095)):
        actual = scores[arm]['overall']['relative_mpjpe_mm']; delta = abs(actual-expected)
        if not delta < .05:
            raise ValueError(f'{arm}: {actual:.6f} mm does not match {expected:.3f} mm')
        checks[arm] = dict(expected_mm=expected, observed_mm=actual, absolute_delta_mm=delta, tolerance_mm=.05)
    summary = {}
    for name in DIMS:
        values = [folds[r]['classification'][name] for r in shared.ROOMS]
        summary[name] = {k: float(np.mean([v[t][k] for v in values])) for t,k in
                         [('action','top1'), ('action','top5'), ('binary','auroc'), ('binary','balanced_accuracy')]}
        summary[name]['room_fisher_ratio'] = float(np.mean([v['room_fisher_ratio'] for v in values]))
    return dict(folds=folds, classification_summary=summary, held=scores,
                paired_tests=prior.paired_tests(scores, pairs=PAIRS), reference_checks=checks)


def write_readme(path, result, json_path, cache):
    s = result['held']; tests = result['paired_tests']; diag = result['classification_summary']
    mp = prior.ENDPOINTS[0]; g = lambda arm, name='overall': prior.group(s[arm], name)[mp]
    full = diag['tf_dyn_full']; base = g(BASE); shrink = g(SHRINK)
    comparison = next(r for r in tests if (r['arm'],r['reference'],r['metric']) == (SHRINK,BASE,mp))
    null = next(r for r in tests if (r['arm'],r['reference'],r['metric']) == (SHRINK,PERM,mp))
    improved = sum(g(SHRINK,r) < g(BASE,r) for r in shared.ROOMS)
    verdict = '显著下降' if shrink < base and comparison['p_holm'] < .05 else '未证实显著下降'
    lines = ['# 第 17 步｜时频动力学特征与收缩原型路由', '',
             f'- **27 类分类**：完整时频特征的三折 Top-1 / Top-5 为 **{full["top1"]:.2%} / {full["top5"]:.2%}**；'
             '第 16a 步幅度时序组合为 7.53% / 30.86%，随机基线为 3.70% / 18.52%。',
             f'- **零标签收缩**：相对 MPJPE **{shrink:.3f} mm**，较常数 {shrink-base:+.3f} mm（{improved}/3 折降低，'
             f'Holm p={comparison["p_holm"]:.4g}，{verdict}）；较置换 {shrink-g(PERM):+.3f} mm（Holm p={null["p_holm"]:.4g}）。',
             f'- 二态软路由为 {g(BINARY):.3f} mm（第 16b 步 114.827 mm）；27 类原始软路由为 {g(ACTION_RAW):.3f} mm。'
             f'常数与真动作 Oracle 复现为 {base:.6f} 与 {g(ORACLE):.6f} mm。六臂均为静态预测，动态恢复率为 0.000%。', '',
             '## 跨房间分类与漂移', '',
             '| 特征 | 维数 | Top-1 | Top-5 | AUROC | 平衡准确率 | Fisher 比 |', '|---|---:|---:|---:|---:|---:|---:|']
    for k,v in diag.items():
        lines.append(f'| `{k}` | {DIMS[k]} | {v["top1"]:.2%} | {v["top5"]:.2%} | {v["auroc"]:.3f} | {v["balanced_accuracy"]:.2%} | {v["room_fisher_ratio"]:.4f} |')
    lines += ['', '三折等权；Fisher 比为最终源域标准化空间内的房间间与房间内平方和之比，只作描述。', '',
              '## Held 结果', '', '每格为相对 MPJPE / PA-MPJPE（mm）。', '',
              '| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |', '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        cells = [' / '.join(f'{prior.group(s[arm], name)[m]:.3f}' for m in prior.ENDPOINTS) for name in prior.GROUPS]
        lines.append('| ' + ' | '.join([f'`{arm}`', *cells]) + ' |')
    lines += ['', '| held | C* | T* | γ* | select 相对 MPJPE (mm) | raw C |', '|---|---:|---:|---:|---:|---:|']
    for room, f in result['folds'].items():
        a = f['selected']; c = f['classification']['tf_dyn_full']['action']['selected_C']
        lines.append(f'| {room} | {a["C"]:g} | {a["T"]:g} | {a["gamma"]:g} | {a["select_relative_mpjpe_mm"]:.3f} | {c:g} |')
    lines += ['', '原始软路由的 C 按 select Top-1 选取；收缩臂联合按 select MPJPE 选取。两者的差异包含选 C 目标的改变。'
              'γ 为每折固定值，不是逐样本置信度。', '', '## 30 人配对检验', '',
              'Δ 为实验臂减对照，单位 mm。10,000 次双侧符号翻转（seed 42），10 项联合 Holm 校正。', '',
              '| 实验臂 | 对照 | 端点 | Δ (mm) | p | Holm p |', '|---|---|---|---:|---:|---:|']
    for r in tests:
        lines.append(f'| `{r["arm"]}` | `{r["reference"]}` | `{r["metric"]}` | {r["mean_delta_mm"]:+.3f} | {r["p"]:.5f} | {r["p_holm"]:.5f} |')
    lines += ['', '## 口径与复现', '',
              '仅读 E01–E03 原始 CSI 幅相与指定标签缓存。每段按标称 100 Hz 拼接；频谱使用同一录像的复数 CSI 和跨天线共轭乘积，'
              '分别去均值、加 Hann 窗、折叠正负频率。绝对幅度包络按 10 包聚合为 10 Hz，未做逐录像 RMS 归一化。'
              '极性不变性只对频率镜像成立，不保证去除其他跨房间漂移；标称频率不代表已用时间戳验证包间隔。', '',
              '各折原型只由 432 段 fit 标签生成。分类器在 432 段 fit 上训练、108 段 select 上选参、540 段源域上重拟合；270 段 held 只用于推理和评分。', '',
              '在仓库根目录运行（已有结果时用 `--out` 指定新路径）：', '', '```powershell',
              '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"', '$env:OMP_NUM_THREADS="1"',
              'python -B my_method/TimeFreqProtoProbe/test_probe.py', 'python -B -u my_method/TimeFreqProtoProbe/run_probe.py', '```', '',
              f'完整结果：[{json_path.name}]({json_path.name})；特征缓存：`{cache.name}`。', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=raw.DATASET_ROOT)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cache', type=Path, default=HERE/'tf_features_E01_E03.npz')
    p.add_argument('--out', type=Path, default=HERE/'timefreq_proto_E01_E03.json')
    args = p.parse_args()
    if args.out.exists() or args.workers < 1:
        p.error('Use a fresh --out path and --workers >= 1')
    root = audit.step14.tta.allowed_path(args.dataset_root).absolute()
    start = time.perf_counter()
    x = feature_cache(args.cache, root, args.workers)
    labels, roots = [], []
    for key in KEYS:
        _, y, _, r = prior.read_record(key)
        labels.append(y); roots.append(r)
    result = run(x, np.stack(labels), np.stack(roots))
    result['protocol'] = dict(rooms=shared.ROOMS, recordings=len(KEYS), seed=42, raw_fields=['CSIamp','CSIphase'],
                              nominal_packet_hz=100, frames=raw.FRAMES, dimensions=DIMS, doppler_band_edges_hz=BANDS.tolist(),
                              c_grid=C_GRID, temperature_grid=T_GRID, gamma_grid=G_GRID, classification_refit_source=True,
                              prototype_fit_only=True, reads_e04=False, uses_env_lag4=False, uses_old_csi_cache=False,
                              holm_family_size=10, sign_flip_draws=prior.DRAWS, cache=str(args.cache), elapsed_seconds=time.perf_counter()-start)
    shared.atomic_json(args.out, result)
    md = HERE/'README.md' if args.out.resolve() == HERE/'timefreq_proto_E01_E03.json' else args.out.with_suffix('.md')
    write_readme(md, result, args.out, args.cache)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
