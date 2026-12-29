"""CPU ridge residuals with source-only joint alpha and gate selection."""
import time

import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from h2b_common import (BASE, FRAMES, GATED, KEYS, OUT, PERSON, RAW, ROOMS, add_delta,
                        center, context, derange, evaluate, load_inputs, paired, relative,
                        shuffle_frames, splits, write, write_json)

ALPHAS = (1e2,1e3,1e4,3e4,1e5,3e5,1e6)
GAMMAS = (0.,.25,.5,.75,1.)


def ridge_basis(x, y, validation):
    train = x.reshape(-1,600)
    norm = StandardScaler().fit(train)
    design = norm.transform(train)
    eig, vectors = eigh(design.T @ design, check_finite=False)
    projected = vectors.T @ (design.T @ y.reshape(-1,48))
    query = norm.transform(validation.reshape(-1,600)) @ vectors
    return query, eig.clip(0), projected


def predict(basis, alpha):
    query, eig, rhs = basis
    return center((query @ (rhs/(eig[:,None]+alpha))).reshape(-1,50,16,3))


def select(x, y, gt_rel, base_rel, people):
    errors = np.zeros((len(ALPHAS),len(GAMMAS)))
    for fit, valid in GroupKFold(3).split(x,groups=people):
        basis = ridge_basis(x[fit],y[fit],x[valid])
        residual = base_rel[valid] - gt_rel[valid]
        for ai, alpha in enumerate(ALPHAS):
            delta = predict(basis,alpha)
            for gi, gamma in enumerate(GAMMAS):
                errors[ai,gi] += np.linalg.norm(residual+gamma*delta,axis=-1).sum()
    errors /= len(x)*50*17  # pelvis contributes zero
    # Resolve exact ties by preferring stronger regularization and then a smaller gate.
    _,_,_,ai,gi = min((errors[i,j],-a,g,i,j) for i,a in enumerate(ALPHAS) for j,g in enumerate(GAMMAS))
    ai_raw = min(range(len(ALPHAS)),key=lambda i:(errors[i,-1],-ALPHAS[i]))
    return ALPHAS[ai], GAMMAS[gi], ALPHAS[ai_raw], errors


def run():
    started = time.monotonic()
    data = load_inputs()
    x = context(data['x'])
    gt_rel = relative(data['gt'])[:,:,1:]
    y = data['target']
    deltas = {name:np.full_like(y,np.nan) for name in (RAW,GATED,'label_shuffle')}
    folds = {}
    for i,(room,source,held) in enumerate(splits()):
        base_rel = data['source_routes'][room][0][:,:,1:]
        alpha,gamma,raw_alpha,grid = select(x[source],y[source],gt_rel[source],base_rel,PERSON[source])
        basis = ridge_basis(x[source],y[source],x[held])
        deltas[RAW][held] = predict(basis,raw_alpha)
        deltas[GATED][held] = gamma*predict(basis,alpha)
        best = RAW if grid[:, -1].min() < grid.min()-1e-12 else GATED
        assert best == GATED  # Gated's grid includes every Raw candidate.
        shuffled = source[derange(len(source),42+i)]
        deltas['label_shuffle'][held] = gamma*predict(ridge_basis(x[source],y[shuffled],x[held]),alpha)
        folds[room] = dict(alpha=alpha,gamma=gamma,raw_alpha=raw_alpha,inner_rel_mpjpe_mm=grid.tolist(),
                           source_subjects=np.unique(PERSON[source]).tolist())
        print(f'{room}: Raw alpha={raw_alpha:g}; Gated alpha={alpha:g}, gamma={gamma:g}',flush=True)
    deltas['recording_frame_shuffle'] = shuffle_frames(deltas[GATED])
    poses = {k:add_delta(data['base'],v) for k,v in deltas.items()}
    scores = {k:evaluate(v,data) for k,v in {**data['baseline'],**poses}.items()}
    tests = paired(scores,1,GATED,BASE,data['metric'])
    control_tests = paired(scores,'ridge_frame_control',GATED,'recording_frame_shuffle',data['metric'])
    obj = dict(version='h2b-ridge-v1',rooms=ROOMS,n_subjects=30,clips=810,
               alphas=ALPHAS,gammas=GAMMAS,folds=folds,scores=scores,tests=tests,
               control_tests=control_tests,control_arm=GATED,zero_shot_validation=data['validation'],
               sources=data['sources'],seconds=time.monotonic()-started,
               oof_file='arm1_ridge_oof.npz')
    write(OUT/obj['oof_file'],lambda f:np.savez_compressed(f,keys=KEYS,target_frames=FRAMES,**poses))
    write_json(OUT/'arm1_ridge_results.json',obj)
    for name,row in scores.items():
        print(name,row['overall'],flush=True)


if __name__ == '__main__':
    run()
