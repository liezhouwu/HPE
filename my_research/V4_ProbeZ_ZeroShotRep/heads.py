"""Source-only multinomial classification and dynamic ridge heads."""
import warnings

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_protocol import LABEL

C_GRID = (1e-4, 3e-4, .001, .003, .01, .03, .1, .3, 1., 3., 10.)
ALPHAS = np.logspace(-1, 5, 7)
LIMBS = (2, 3, 5, 6, 12, 13, 15, 16)
DYNAMIC_METRICS = ('speed_r', 'extension_r', 'amplitude_r', 'pca_r2')


def standardized_blocks(features, names, rows, queries):
    training, validation = [], [[] for _ in queries]
    for name in names:
        x = features[name]
        scaler = StandardScaler().fit(x[rows])
        weight = np.sqrt(x.shape[-1]) if len(names) > 1 else 1.
        training.append(scaler.transform(x[rows])/weight)
        for blocks, idx in zip(validation, queries):
            blocks.append(scaler.transform(x[idx])/weight)
    return np.concatenate(training, axis=1), [np.concatenate(blocks, axis=1) for blocks in validation]


def classifier(x, y, c):
    model = LogisticRegression(C=c, solver='lbfgs', max_iter=1000, tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    np.testing.assert_array_equal(model.classes_, np.arange(27))
    return model


def nll(z, y):
    return float(np.mean(logsumexp(z, axis=1)-z[np.arange(len(y)), y]))


def fit_temperature(z, y):
    optimum = minimize_scalar(lambda t: nll(z/np.exp(t), y), bounds=(np.log(.05), np.log(50)),
                              method='bounded', options={'xatol': 1e-5})
    if not optimum.success:
        raise RuntimeError('Source temperature optimization failed')
    return float(np.exp(optimum.x))


def tune_classifier(features, names, source, inner, labels=LABEL):
    if len(set(names)) != len(names) or not names:
        raise ValueError('Invalid feature block selection')
    oof = np.full((len(C_GRID), len(source), 27), np.nan)
    for train, valid in inner:
        x, (z,) = standardized_blocks(features, names, train, [valid])
        idx = np.searchsorted(source, valid)
        for i, c in enumerate(C_GRID):
            oof[i, idx] = classifier(x, labels[train], c).decision_function(z)
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete source OOF logits')
    losses = [nll(z, labels[source]) for z in oof]
    best = int(np.argmin(losses))
    z = oof[best]
    t = fit_temperature(z, labels[source])
    return dict(c=C_GRID[best], t=t, source_nll=losses[best], source_cal_nll=nll(z/t, labels[source])), z


def fit_classifier(features, names, source, held, variants, config, labels=LABEL):
    x, _ = standardized_blocks(features, names, source, [])
    model = classifier(x, labels[source], config['c'])
    logits = {}
    for mode, arrays in variants.items():
        blocks = []
        for name in names:
            scaler = StandardScaler().fit(features[name][source])
            weight = np.sqrt(arrays[name].shape[-1]) if len(names) > 1 else 1.
            blocks.append(scaler.transform(arrays[name][held])/weight)
        logits[mode] = model.decision_function(np.concatenate(blocks, axis=1))
    return logits


def centered(array):
    return array-array.mean(axis=1, keepdims=True)


def context(frames):
    idx = (np.arange(frames.shape[1])[:, None]+np.array([-1, 0, 1])).clip(0, frames.shape[1]-1)
    return centered(frames[:, idx].reshape(len(frames), frames.shape[1], -1))


def dynamic_targets(gt):
    rel = gt-gt[:, :, :1]
    signed = centered(rel).reshape(len(gt), gt.shape[1], 51)
    speed = np.linalg.norm(np.diff(gt, axis=1), axis=-1).mean(axis=-1)
    speed = np.column_stack((speed[:, 0], speed))
    extension = np.linalg.norm(rel[:, :, LIMBS], axis=-1).mean(axis=-1)
    amplitude = np.linalg.norm(signed, axis=-1)
    return centered(np.stack((speed, extension, amplitude), axis=-1)), signed


def rows(x, idx):
    return x[idx].reshape(-1, x.shape[-1])


def pca_basis(target, idx):
    y = rows(target, idx)
    mean = y.mean(0)
    y = y-mean
    _, vectors = eigh(y.T @ y, subset_by_index=(y.shape[-1]-12, y.shape[-1]-1), check_finite=False)
    return mean, vectors[:, ::-1].copy()


def project(targets, idx, basis):
    scalars, pose = targets
    mean, vectors = basis
    return np.column_stack((rows(scalars, idx), (rows(pose, idx)-mean) @ vectors))


def ridge_basis(x, targets, train, pca):
    xtr = rows(x, train)
    scaler = StandardScaler().fit(xtr)
    xtr = scaler.transform(xtr)
    y = project(targets, train, pca)
    mean = y.mean(0)
    eigen, vec = eigh(xtr.T @ xtr, check_finite=False)
    return scaler, eigen.clip(min=0), vec, vec.T @ (xtr.T @ (y-mean)), mean, y.var(0)


def choose_ridge(x, targets, inner, bases):
    losses = np.zeros(len(ALPHAS))
    for (train, val), pca in zip(inner, bases):
        scaler, eigen, vec, rhs, mean, var = ridge_basis(x, targets, train, pca)
        a = scaler.transform(rows(x, val)) @ vec
        truth = project(targets, val, pca)
        for i, alpha in enumerate(ALPHAS):
            pred = a @ (rhs/(eigen[:, None]+alpha))+mean
            err = np.square(pred-truth).mean(0)/var.clip(min=1e-12)
            losses[i] += (err[:3].sum()+err[3:].mean())/4
    best = int(np.argmin(losses))
    return float(ALPHAS[best]), float(losses[best]/len(inner))


def fit_ridge(x, targets, train, held, pca, alpha, variants):
    scaler, eigen, vec, rhs, mean, _ = ridge_basis(x, targets, train, pca)
    coefficients = vec @ (rhs/(eigen[:, None]+alpha))
    pred = {key: (scaler.transform(rows(a, held)) @ coefficients+mean).reshape(len(held), 50, 15)
            for key, a in variants.items()}
    return pred, project(targets, held, pca).reshape(len(held), 50, 15)
