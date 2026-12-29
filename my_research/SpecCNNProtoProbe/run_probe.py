"""Step 18b: symmetric Doppler CNN static prototype routing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy import fft
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
DEPENDENCIES = BENCH / 'gemini'
sys.path.insert(0, str(BENCH))
import my_method
# The original Step 16b–18a packages live in the sibling gemini tree.
my_method.__path__ = [str(DEPENDENCIES), *my_method.__path__]
from my_method.GeoRoutingProbe import run_probe as geo
from my_method.TimeFreqProtoProbe import run_probe as tf

prior, shared = geo.prior, geo.shared
KEYS, ROOM, PERSON, ACTION = geo.KEYS, geo.ROOM, geo.PERSON, geo.ACTION
LABEL = np.array([prior.ACTION_MAP[a] for a in ACTION])
LARGE = ~np.isin(shared.ACTIONS, shared.STATIC)
SEED = 42
SEEDS = (42, 43, 44)
EPOCHS, BATCH = 80, 32
GRID = ((.001, .2), (.01, .2), (.01, .4), (.05, .4))
TEMPS = (.5, 1., 1.5, 2., 3.)
ALPHAS = (0., .25, .5, .75, 1.)
GAMMAS = geo.G_GRID
BASE, TF, CNN, FUSE, PERM, ORACLE = (
    prior.BASE, 'ce_tf105_entropy', 'spec_cnn_entropy', 'spec_cnn_plus_tf105_entropy',
    'spec_cnn_entropy_perm', prior.OA)
ARMS = (BASE, TF, CNN, FUSE, PERM, ORACLE)
PAIRS = ((CNN, BASE), (CNN, TF), (CNN, PERM), (FUSE, BASE), (FUSE, TF))
CHECKS = {BASE: 115.357, TF: 113.096, ORACLE: 81.095}
ROOT = BENCH.parents[1] / 'my_dataset'
CACHE = HERE / 'spec2d_E01_E03.npz'
OUTPUT = HERE / 'spec_cnn_proto_E01_E03.json'
VERSION = 'spec2d-v1'
SHAPE = (5, 24, 50)
PACKETS, NFFT = 2970, 128
STARTS = np.linspace(0, PACKETS - NFFT, SHAPE[2]).round().astype(int)
WINDOW = np.hanning(NFFT)
K = np.arange(1, NFFT//2 + 1)
# Choose integer edges nearest geometric spacing, reserving one bin per band.
EDGES = [0]
for i, edge in enumerate(np.geomspace(1, 65, SHAPE[1]+1)[1:], 1):
    EDGES.append(int(np.clip(round(edge)-1, EDGES[-1]+1, len(K)-(SHAPE[1]-i))))
EDGES = np.asarray(EDGES)


def spectrogram(a, h, c):
    """Window-local demeaning; folded power sum per band, then link moments."""
    if any(x.shape != (3, 114, PACKETS) for x in (a, h, c)):
        raise ValueError('Expected [3,114,2970] input')
    channels = []
    for signal, spread in ((h, True), (c, True), (a, False)):
        avg = np.empty((SHAPE[1], SHAPE[2]))
        std = np.empty_like(avg) if spread else None
        for t, start in enumerate(STARTS):
            x = np.asarray(signal[..., start:start+NFFT], dtype=np.complex128).reshape(-1, NFFT)
            z = fft.fft((x-x.mean(axis=-1, keepdims=True))*WINDOW, axis=-1, workers=1)
            p = (np.abs(z[:, K])**2 + np.abs(z[:, -K])**2)/(NFFT*np.dot(WINDOW, WINDOW))
            p[:, -1] *= .5
            bands = np.add.reduceat(p, EDGES[:-1], axis=-1)
            avg[:, t] = np.log1p(bands.mean(axis=0))
            if spread:
                std[:, t] = np.log1p(bands.std(axis=0))
        channels.append(avg)
        if spread:
            channels.append(std)
    grid = np.asarray(channels, dtype=np.float32)
    if not np.isfinite(grid).all():
        raise ValueError('Nonfinite 2D spectrum')
    return grid


def fit_spec_norm(training):
    """Only fit clips are accepted; aggregate their recording and time axes."""
    if training.ndim != 4 or training.shape[1:] != SHAPE or not len(training):
        raise ValueError('Invalid fit-only spectrum tensor')
    mean = training.mean((0, 3), dtype=np.float64)[..., None]
    std = training.std((0, 3), dtype=np.float64)[..., None].clip(min=1e-6)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Nonfinite training spectrum statistics')
    return mean.astype(np.float32), std.astype(np.float32)


def guard_path(path):
    path = Path(path)
    if any(re.fullmatch(r'e04|s(?:3[1-9]|40)|env_lag4|csi_cache', part, re.I)
           for part in path.parts):
        raise ValueError(f'Forbidden path: {path}')
    return path


def read_spec(root, key):
    key = tuple(key)
    if key not in geo.ALLOWED:
        raise ValueError(f'Outside E01–E03 allowlist: {key}')
    root = guard_path(root).absolute()
    if guard_path(root.resolve()) != root:
        raise ValueError(f'Redirected dataset root: {root}')
    return spectrogram(*tf.raw_read(root, key))


def feature_cache(path, root, workers):
    path = guard_path(path).absolute()
    if guard_path(path.resolve()) != path:
        raise ValueError(f'Redirected spectrum cache: {path}')
    tmp = path.with_suffix('.npz.tmp')
    if tmp.resolve() != tmp:
        raise ValueError(f'Redirected temporary cache: {tmp}')
    root = guard_path(root).absolute()
    if guard_path(root.resolve()) != root:
        raise ValueError(f'Redirected dataset root: {root}')
    shape = (len(KEYS), *SHAPE)
    data = np.zeros(shape, dtype=np.float32)
    done = np.zeros(len(KEYS), dtype=bool)
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if (z['version'].item() != VERSION or not np.array_equal(z['keys'], KEYS)
                    or z['dataset_root'].item() != str(root) or not np.array_equal(z['edges'], EDGES)):
                raise ValueError('Incompatible spectra cache metadata')
            data, done = z['features'], z['done']
        if data.shape != shape or data.dtype != np.float32 or done.shape != (len(KEYS),) or done.dtype != bool:
            raise ValueError('Invalid spectra cache shape or dtype')
        if not np.isfinite(data[done]).all():
            raise ValueError('Nonfinite completed cache rows')

    def save():
        with tmp.open('wb') as f:
            np.savez(f, features=data, done=done, keys=KEYS, version=VERSION,
                     edges=EDGES, dataset_root=str(root))
        tmp.replace(path)

    missing = np.flatnonzero(~done)
    print(f'Spec cache: {done.sum()}/{len(KEYS)} already present', flush=True)
    if len(missing):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, len(missing), 10):
                batch = missing[offset:offset+10]
                futures = {pool.submit(read_spec, root, KEYS[i]): i for i in batch}
                try:
                    for future, i in futures.items():
                        data[i] = future.result()
                        done[i] = True
                finally:
                    save()
                if (offset+10) % 50 == 0 or done.all():
                    print(f'Spec cache: {done.sum()}/{len(KEYS)} complete', flush=True)
    if data.shape != shape or not done.all() or not np.isfinite(data).all():
        raise ValueError('Incomplete spectra cache')
    return data


def network(dropout):
    def block(a, b, pool):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(), pool)
    return nn.Sequential(block(5, 24, nn.MaxPool2d(2)), block(24, 48, nn.MaxPool2d(2)),
                         block(48, 64, nn.AdaptiveAvgPool2d(1)), nn.Flatten(),
                         nn.Dropout(dropout), nn.Linear(64, 27))


def augment(x, rng):
    b, _, f, t = x.shape
    device = x.device
    def uniform(shape):
        return torch.rand(shape, device=device, generator=rng)
    def band(n, cap):
        width = torch.randint(1, cap+1, (b, 1), device=device, generator=rng)
        start = (uniform((b, 1))*(n-width+1)).long()
        positions = torch.arange(n, device=device)[None, :]
        return (positions >= start) & (positions < start+width)
    mask = (band(f, 4)[:, None, :, None] | band(t, 8)[:, None, None, :]) & (uniform((b, 1, 1, 1)) < .5)
    scale = torch.randn((b, SHAPE[0], 1, 1), device=device, generator=rng) * .1
    scale = torch.where(uniform((b, 1, 1, 1)) < .5, scale.exp(), 1.)
    return (x*scale).masked_fill(mask, 0.)


def train_cnn(x, labels, wd, dropout, seed, device, epochs):
    mean, std = fit_spec_norm(x)
    dev = torch.device(device)
    cuda_devices = [dev.index or 0] if dev.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        rng = torch.Generator(device=dev).manual_seed(seed)
        model = network(dropout).to(dev, memory_format=torch.channels_last)
        tx = torch.as_tensor((x-mean)/std, device=dev)
        ty = torch.as_tensor(labels, dtype=torch.long, device=dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=.1)
        for _ in range(epochs):
            for ids in torch.randperm(len(tx), device=dev, generator=rng).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss_fn(model(augment(tx[ids], rng).contiguous(memory_format=torch.channels_last)), ty[ids]).backward()
                optimizer.step()
            scheduler.step()
    return model.eval(), mean, std


@torch.inference_mode()
def cnn_logits(fit, x):
    model, mean, std = fit
    dev = next(model.parameters()).device
    tx = torch.as_tensor((x-mean)/std, device=dev)
    # Eval-mode BatchNorm and fixed statistics make each prediction clip-local.
    logits = np.concatenate([model(b.contiguous(memory_format=torch.channels_last)).cpu().numpy()
                             for b in tx.split(BATCH)]).astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite CNN logits')
    return logits


def split_source(rooms):
    two = [np.flatnonzero(rooms == r) for r in np.unique(rooms)]
    if len(two) != 2 or not all(map(len, two)):
        raise ValueError('Inner-LORO requires two source rooms')
    a, b = two
    return ((a, b), (b, a))


def tf_fit_predict(x, actions, xv, c):
    mean, std = geo.feature_scale(x)
    w, b, _ = geo.fit_router('ce', (x-mean)/std, None, actions, None, c)
    return ((xv-mean)/std) @ w.T + b


def calibration_errors(logits, gamma, held_groups):
    errors = []
    for val, proto, y_val in held_groups:
        p, g = geo.route(logits[val], 1., gamma, True)
        errors.append(geo.pose_error(geo.apply_gate(p, g, proto), y_val))
    return errors, float(np.average(errors, weights=[len(val) for val, _, _ in held_groups]))


def fit_source(spec, tf105, y, actions, rooms, *, device='cpu', epochs=EPOCHS, verbose=False):
    """All arguments are source-only, including the inner calibration targets."""
    splits = split_source(rooms)
    groups = [(val, prior.static_prototypes(y, actions, train), y[val].astype(np.float64))
              for train, val in splits]
    labels = np.array([prior.ACTION_MAP[a] for a in actions])
    tf_cal = geo.calibrate(tf105, y, actions, rooms, splits, 'source_norm', 'ce', (True,))[True]
    tf_params = dict(tf_cal)
    tf_params.update({k: tf_cal['selected'][k] for k in ('C','T','gamma0')})
    tf_params.setdefault('gamma0', 0.)
    tf_oof = np.empty((len(spec), 27))
    for train, val in splits:
        tf_oof[val] = tf_fit_predict(tf105[train], actions[train], tf105[val], tf_params.get('C', .01))
    oof, trials = {}, []
    for wd, dropout in GRID:
        logits = np.empty_like(tf_oof)
        for train, val in splits:
            model = train_cnn(spec[train], labels[train], wd, dropout, SEED, device, epochs)
            logits[val] = cnn_logits(model, spec[val])
        oof[wd, dropout] = logits
        for t, gamma in product(TEMPS, GAMMAS):
            errors, mean = calibration_errors(logits/t, gamma, groups)
            trials.append(dict(wd=wd, dropout_p=dropout, T=t, gamma0=gamma, mpjpe_mm=mean, by_direction_mm=errors))
        if verbose:
            print(f'  Inner CNN wd={wd} dropout={dropout} complete', flush=True)
    chosen = min(trials, key=lambda r: (round(r['mpjpe_mm'], 10), r['gamma0'], r['wd'], r['dropout_p'], r['T']))
    zc = oof[chosen['wd'], chosen['dropout_p']]/chosen['T']
    zt = tf_oof/tf_params['T']
    fusion = []
    for alpha, gamma in product(ALPHAS, GAMMAS):
        errors, mean = calibration_errors(alpha*zc + (1-alpha)*zt, gamma, groups)
        fusion.append(dict(alpha=alpha, gamma0=gamma, mpjpe_mm=mean, by_direction_mm=errors))
    blend = min(fusion, key=lambda r: (round(r['mpjpe_mm'], 10), r['alpha'], r['gamma0']))
    models = []
    for seed in SEEDS:
        models.append(train_cnn(spec, labels, chosen['wd'], chosen['dropout_p'], seed, device, epochs))
        if verbose:
            print(f'  Source CNN seed {seed} complete', flush=True)
    return models, dict(cnn=chosen, tf105=tf_params, fusion=blend, cnn_grid=trials, fusion_grid=fusion,
                        directions=[dict(train_room=str(rooms[t[0]]), val_room=str(rooms[v[0]]),
                                         train_n=len(t), val_n=len(v)) for t, v in splits])


def fit_fold(spec, tf105, y, actions, rooms, source, **kwargs):
    """Slice before any normalization, calibration, or final retraining."""
    return fit_source(spec[source], tf105[source], y[source], actions[source], rooms[source], **kwargs)


def classify(logits, labels):
    out = geo.score_actions(logits, labels)
    p = softmax(logits, axis=1)
    large = p[:, LARGE].sum(1)
    return dict(**out, large_vs_static_auroc=float(roc_auc_score(LARGE[labels], large)),
                large_vs_static_accuracy=float(np.mean((large >= .5) == LARGE[labels])))


def truth_arrays(y, root):
    return np.concatenate((y.reshape(len(KEYS), 50, 48), root), axis=-1)


def run(spec, x, y, root, device):
    truth = truth_arrays(y, root)
    pred = {arm: np.full((len(KEYS), 16, 3), np.nan) for arm in ARMS}
    logits = {arm: np.full((len(KEYS), 27), np.nan) for arm in (TF, CNN, FUSE)}
    folds = {}
    for room in shared.ROOMS:
        start = time.perf_counter()
        subjects = shared.split_fold(room)
        fit, select, held = [np.flatnonzero(np.isin(PERSON, subjects[k])) for k in ('fit', 'select', 'held')]
        source = np.sort(np.r_[fit, select])
        if (tuple(map(len, (fit, select, held))) != (432, 108, 270)
                or len(np.unique(np.r_[source, held])) != len(KEYS)
                or np.any(ROOM[source] == room) or not np.all(ROOM[held] == room)):
            raise ValueError(f'Invalid outer split: {room}')
        print(f'{room}: Inner-LORO + final source ensemble', flush=True)
        models, params = fit_fold(spec, x, y, ACTION, ROOM, source, device=device, verbose=True)
        proto = prior.static_prototypes(y, ACTION, fit)
        tf_param, cnn_param, fuse_param = (params[k] for k in ('tf105', 'cnn', 'fusion'))
        raw_tf = tf_fit_predict(x[source], ACTION[source], x[held], tf_param['C'])
        raw_cnn = np.mean([cnn_logits(model, spec[held]) for model in models], axis=0)
        zt, zc = raw_tf/tf_param['T'], raw_cnn/cnn_param['T']
        alpha = fuse_param['alpha']
        zf = alpha*zc + (1-alpha)*zt
        all_gates = {}
        perm = prior.routing_permutation(len(held))
        for arm, z, g0 in ((TF, zt, tf_param['gamma0']), (CNN, zc, cnn_param['gamma0']),
                            (FUSE, zf, fuse_param['gamma0'])):
            logits[arm][held] = z
            p, gamma = geo.route(z, 1., g0, True)
            pred[arm][held] = geo.apply_gate(p, gamma, proto)
            all_gates[arm] = float(gamma.mean())
            if arm == CNN:
                pred[PERM][held] = geo.apply_gate(p[perm], gamma[perm], proto)
        pred[BASE][held] = proto['global']
        pred[ORACLE][held] = proto['action'][LABEL[held]]
        folds[room] = dict(subjects=subjects, counts=dict(fit=432, select=108, source=540, held=270),
                           calibration=params, mean_held_gamma=all_gates, held_permutation=perm.tolist(),
                           classification={a: classify(logits[a][held], LABEL[held]) for a in logits})
        print(f'{room} complete ({time.perf_counter()-start:.1f}s)', flush=True)
    scores = {a: prior.evaluate_static(p, truth) for a, p in pred.items()}
    checks = {}
    for arm, expected in CHECKS.items():
        value = scores[arm]['overall']['relative_mpjpe_mm']
        delta = abs(value-expected)
        if delta >= .05:
            raise ArithmeticError(f'{arm}: expected {expected:.3f}, observed {value:.3f} mm')
        checks[arm] = dict(expected_mm=expected, actual_mm=value, abs_delta_mm=delta, tolerance_mm=.05)
    classification = {arm: classify(z, LABEL) for arm, z in logits.items()}
    return dict(protocol=dict(rooms=shared.ROOMS, recordings=len(KEYS), seed=SEED, train_seeds=SEEDS,
                              epochs=EPOCHS, batch_size=BATCH, device=device, torch_version=torch.__version__,
                              gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                              parameters=sum(p.numel() for p in network(.2).parameters()),
                              normalization='training-only channel x band; eval-mode BN',
                              frequency_edges_zero_indexed=EDGES.tolist(), window_starts=STARTS.tolist(),
                              cnn_augmentation='independent per-sample masks and lognormal gain; train only',
                              tf105='Step 18a CE selected logits regenerated from Step 17 cache',
                              paired_draws=prior.DRAWS, test_family='5 pairs x 2 endpoints, joint Holm'),
                folds=folds, scores=scores, classification=classification,
                baseline_checks=checks, paired_tests=prior.paired_tests(scores, pairs=PAIRS))


def write_readme(result):
    s, c, folds = (result[k] for k in ('scores', 'classification', 'folds'))
    mpjpe = 'relative_mpjpe_mm'
    delta = lambda a, b: s[a]['overall'][mpjpe] - s[b]['overall'][mpjpe]
    test = {(r['arm'], r['reference'], r['metric']): r for r in result['paired_tests']}
    cnn_d = delta(CNN, TF)
    fuse_d = delta(FUSE, TF)
    cnn_p = test[CNN, TF, mpjpe]['p_holm']
    fuse_p = test[FUSE, TF, mpjpe]['p_holm']
    top = 100*(c[CNN]['top1']-c[TF]['top1'])
    alphas = ', '.join(f'{room}={v["calibration"]["fusion"]["alpha"]:g}' for room, v in folds.items())
    lines = ['# 第 18b 步：SpecCNNProtoProbe', '', '## 结论', '',
             f'- **跨房间分类 Top-1：** CNN 相对 TF105 为 {top:+.2f} 个百分点。',
             f'- **是否显著超过 113.096 mm 基线：** {"是" if cnn_d < 0 and cnn_p < .05 else "否"}。'
             f'CNN 相对复现的 TF105 基线变化 {cnn_d:+.3f} mm，Holm p={cnn_p:.4g}。',
             f'- **融合：** 相对 TF105 为 {fuse_d:+.3f} mm（Holm p={fuse_p:.4g}），'
             f'相对 CNN 为 {delta(FUSE, CNN):+.3f} mm（描述性比较，无预设配对检验）。Inner-LORO 的 α：{alphas}。',
             f'  {"融合的点估计低于两个单臂，支持互补的可能；与 CNN 的差异尚未做显著性检验。" if fuse_d < 0 and delta(FUSE, CNN) < 0 else "融合未同时优于两个单臂，未取得两者互补的明确姿态误差证据。"}',
             '- 所有预测均为录像级静态相对姿态；不代表帧同步动态恢复、绝对定位或 E04 泛化。', '',
             '## Held 27 类分类', '',
             'AUROC 以 18 个大动作概率之和为得分；二分类准确率用固定 0.5 阈值。', '',
             '| 分组 | 实验臂 | Top-1 | Top-5 | 大动作 vs 静根 AUROC | 二分类准确率 |',
             '|---|---|---:|---:|---:|---:|']
    for group, rows in [('overall', c), *((r, f['classification']) for r, f in folds.items())]:
        for arm, m in rows.items():
            lines.append(f"| {group} | `{arm}` | {m['top1']:.2%} | {m['top5']:.2%} | "
                         f"{m['large_vs_static_auroc']:.4f} | {m['large_vs_static_accuracy']:.2%} |")
    lines.extend(['', '## Held 静态六臂（相对 MPJPE / PA-MPJPE，mm）', '',
                  '| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for arm, m in s.items():
        cells = (m['overall'], m['large_18'], m['static_root_9'], *(m['by_room'][r] for r in shared.ROOMS))
        lines.append(f'| `{arm}` | ' + ' | '.join(f"{v[mpjpe]:.3f} / {v['pa_mpjpe_mm']:.3f}" for v in cells) + ' |')
    lines.extend(['', '## Inner-LORO 选参', '',
                  '| Held | TF105 C | TF105 T | TF105 γ₀ | CNN wd | CNN dropout | CNN T | CNN γ₀ | 融合 α | 融合 γ₀ |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for room, fold in folds.items():
        p = fold['calibration']
        nums = [p[arm][k] for arm, keys in (('tf105', ('C', 'T', 'gamma0')), ('cnn', ('wd', 'dropout_p', 'T', 'gamma0')),
                                            ('fusion', ('alpha', 'gamma0'))) for k in keys]
        lines.append(f'| {room} | ' + ' | '.join(f'{n:g}' for n in nums) + ' |')
    lines.extend(['', '## 30 人配对统计', '', '10,000 次双侧符号翻转，10 项联合 Holm 校正；负值表示实验臂误差较低。', '',
                  '| 实验臂 | 参照 | 端点 | Δ mm | p | Holm p |', '|---|---|---|---:|---:|---:|'])
    for row in result['paired_tests']:
        lines.append(f"| `{row['arm']}` | `{row['reference']}` | {row['metric']} | {row['mean_delta_mm']:+.3f} | "
                     f"{row['p']:.4g} | {row['p_holm']:.4g} |")
    lines.extend(['', '## 复现', '', '从 `benchmark_research` 根目录运行；启用带 CUDA 的 PyTorch 环境。', '',
                  '```powershell', '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"', '$env:OMP_NUM_THREADS="1"',
                  'python -B my_method/SpecCNNProtoProbe/test_probe.py',
                  'if ($LASTEXITCODE -ne 0) { throw "SpecCNNProtoProbe tests failed" }',
                  'python -B -u my_method/SpecCNNProtoProbe/run_probe.py --device cuda', '```', '',
                  '- [正式结果](spec_cnn_proto_E01_E03.json)，[可续存的 2D 特征缓存](spec2d_E01_E03.npz)。',
                  '- 第 17 步与 18a 的实现、TF105 缓存和第 16b 步依赖从同一 `benchmark_research/gemini` 树复用。',
                  '- 810 段录像的 5×24×50 特征保留能量尺度；每次标准化与 BatchNorm 只从当次训练数据估计。',
                  '- 同一外层折的两个内层方向使用各自训练房的原型；最终部署原型只用外层 fit 432 段。',
                  '- CNN 使用 80 epochs；最终每折源域 540 段、三个种子平均 logits。融合在源域内用两个已校准温度选择 α 和 γ₀。',
                  '- 逐折详细网格、受试者级差值、复现哨兵和置换索引见 JSON。', ''])
    path = HERE / 'README.md'
    tmp = path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.workers < 1:
        cli.error('--workers must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        cli.error('CUDA requested but not available in this PyTorch environment')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    start = time.perf_counter()
    x, y, root = geo.load_data()
    print('Loaded 810 TF105 rows and verified pose targets', flush=True)
    spec = feature_cache(CACHE, ROOT, args.workers)
    result = run(spec, x, y, root, args.device)
    result['protocol']['seconds'] = time.perf_counter()-start
    shared.atomic_json(OUTPUT, result)
    write_readme(result)
    print(f'Completed: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()







