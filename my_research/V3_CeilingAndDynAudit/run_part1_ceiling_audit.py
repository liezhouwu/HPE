"""Frozen OOF replay and matched static/dynamic oracle ceilings."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from audit_common import ACTION, ACTIONS, KEYS, ROOM, ROOMS, frozen_history, loro_splits, write_json


def clip_static(gt):
    return np.broadcast_to(gt.mean(axis=1, keepdims=True), gt.shape)


def geometric_median(points):
    """Pointwise 3D median, using modified Weiszfeld at coincident points."""
    estimate = points.mean(axis=0)
    for _ in range(500):
        residual = points - estimate
        distance = np.linalg.norm(residual, axis=-1)
        nonzero = distance > 1e-12
        weights = np.divide(1., distance, out=np.zeros_like(distance), where=nonzero)
        gradient = (residual * weights[..., None]).sum(axis=0)
        magnitude = np.linalg.norm(gradient, axis=-1)
        fraction = np.divide((~nonzero).sum(axis=0), magnitude,
                             out=np.ones_like(magnitude), where=magnitude > 0)
        total = weights.sum(axis=0)[..., None]
        step = np.divide(gradient, total, out=np.zeros_like(gradient), where=total > 0)
        step *= (1 - fraction.clip(0, 1))[..., None]
        estimate += step
        if np.max(np.abs(step)) <= 1e-7:
            return estimate
    # At an optimum close to a data point, Weiszfeld can converge very slowly.
    flat_points = points.reshape(len(points), -1, 3)
    flat_estimate = estimate.reshape(-1, 3)
    for j, point in enumerate(flat_estimate):
        if np.max(np.abs(step.reshape(-1, 3)[j])) <= 1e-7:
            continue
        cloud = flat_points[:, j]
        for candidate in cloud:
            delta = candidate-cloud
            radius = np.linalg.norm(delta, axis=1)
            nonzero = radius > 1e-12
            if np.linalg.norm((delta[nonzero]/radius[nonzero, None]).sum(axis=0)) <= (~nonzero).sum():
                point[:] = candidate
                break
        else:
            # Smooth to sub-micrometre resolution to make the near-coincident optimum tractable.
            def objective(x):
                delta = x-cloud
                radius = np.sqrt((delta**2).sum(axis=1) + 1e-12)
                return radius.sum(), (delta/radius[:, None]).sum(axis=0)
            fitted = minimize(objective, point, method='BFGS', jac=True, options={'gtol': 1e-9})
            if fitted.fun <= objective(point)[0] + 1e-10:
                point[:] = fitted.x
    return estimate


def oracles(gt):
    root = gt[:, :, :1]
    rel = gt - root
    clip = clip_static(gt)
    root_clip = clip[:, :, :1]
    rel_clip = clip - root_clip
    template = np.empty_like(gt)
    root_median = np.empty_like(root[:, :1])
    rel_median = np.empty_like(rel[:, :1])
    for _, source, held in loro_splits():
        for action in ACTIONS:
            train = source[ACTION[source] == action]
            test = held[ACTION[held] == action]
            root_median[test, 0] = geometric_median(root[train].mean(1))
            rel_median[test, 0] = geometric_median(rel[train].mean(1))
            template[test] = gt[train].mean(axis=0)
    return {
        'action_static_median': np.broadcast_to(root_median + rel_median, gt.shape),
        'action_static_mean': clip_static(template),
        'action_dynamic_template': template,
        'clip_static': clip,
        'action_rel_clip_root': root_clip + rel_median,
        'clip_rel_action_root': root_median + rel_clip,
    }


def route_diagnostics(history):
    """Recreate the relative routing logits and V3's separate axis temperatures."""
    step = history.read_json(history.STEP20)
    v3 = history.read_json(history.LEDGER)['models'][history.ARM][history.V3]
    logits = np.empty((len(KEYS), 27))
    with np.load(history.safe(history.TF), allow_pickle=False) as tf:
        metadata = json.loads(tf['meta'].item())
        for room, _, held in loro_splits():
            cfg = step['primary'][history.ARM]['folds'][room]['calibration']
            cnn_path = history.GEO / 'predictions' / f'{history.ARM}_{room}.npz'
            with np.load(history.safe(cnn_path), allow_pickle=False) as cnn:
                np.testing.assert_array_equal(cnn['held_keys'], KEYS[held])
                # Match the router's member-wise scaling before averaging.
                cnn_scaled = (cnn['held_cnn_members'] / cfg['cnn']['T']).mean(axis=0)
            tf_raw = tf[f'held_tf_{room}'][held] * metadata[room]['params']['tf105']['T']
            alpha = cfg['fusion']['alpha']
            logits[held] = alpha * cnn_scaled + (1-alpha) * (tf_raw / cfg['tf']['T'])
    def classify(z, actions):
        logp = log_softmax(z, axis=1)
        entropy = -(np.exp(logp) * logp).sum(axis=1).mean()
        return dict(top1=float((np.asarray(ACTIONS)[z.argmax(1)] == actions).mean()),
                    entropy_nats=float(entropy), entropy_norm=float(entropy / np.log(27)))
    result = {'relative': {'overall': classify(logits, ACTION)}, 'root_axes': {}}
    for room, _, held in loro_splits():
        result['relative'][room] = classify(logits[held], ACTION[held])
    for axis, letter in enumerate('xyz'):
        scaled = logits.copy()
        for room, _, held in loro_splits():
            scaled[held] /= v3['calibration'][room]['axis'][axis]['T']
        result['root_axes'][letter] = {'overall': classify(scaled, ACTION)}
        for room, _, held in loro_splits():
            result['root_axes'][letter][room] = classify(scaled[held], ACTION[held])
    return result


def run():
    history = frozen_history()
    harness = history.history_eval()
    gt, pred, v3, inputs = history.reconstruction()
    _, validation = history.check_zero(harness, gt, pred, v3)
    scores = {name: harness.summarize(pose, gt, KEYS)[0]
              for name, pose in {**pred, **oracles(gt)}.items()}
    base, ours, oracle = [scores[k]['overall'] for k in
                          ('const_sentinel', 'ours_v2', 'action_static_median')]
    def value(row, metric):
        if metric in ('root_rmse_y_mm', 'root_rmse_z_mm'):
            return row['root_rmse_xyz_mm']['xyz'.index(metric.removesuffix('_mm')[-1])]
        return row[metric]
    dividends = {}
    for metric in (*history.FOUR, 'root_rmse_y_mm', 'root_rmse_z_mm'):
        num, den = value(base, metric) - value(ours, metric), value(base, metric) - value(oracle, metric)
        ratio = 100*num/den if abs(den) > 1e-10 else None
        dividends[metric] = dict(ours_gain_mm=num, oracle_gain_mm=den, algebraic_percent=ratio,
                                 absorbed_percent=ratio if den > 1e-10 else None,
                                 valid_positive_dividend=den > 1e-10)
    by_action = {action: dict(clip_static=scores['clip_static']['by_action'][action],
                              ours_v2=scores['ours_v2']['by_action'][action]) for action in ACTIONS}
    top = {name: sorted(ACTIONS, key=lambda a: -by_action[a][name]['rel_mpjpe_mm'])[:5]
           for name in ('clip_static', 'ours_v2')}
    result = dict(inputs=inputs, zero_shot_validation=validation, scores=scores,
                  static_action_dividend=dividends, by_action=by_action, top5_by_rel=top,
                  route_diagnostics=route_diagnostics(history))
    write_json('part1_ceiling.json', result)
    for name, row in scores.items():
        print(name, [round(row['overall'][k], 3) for k in history.FOUR], flush=True)


if __name__ == '__main__':
    run()
