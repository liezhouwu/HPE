"""Historical replay uses the archived splits before any Stage 3 sampling."""
import json
import sys

import numpy as np
import torch

from config import PROBE_F, ROOMS, STAGE2B, safe


def check(name, observed, reference):
    a, b = (np.atleast_1d(np.asarray(x, float)) for x in (observed, reference))
    if a.shape != b.shape or not (np.abs(a-b) < .001).all():
        raise ValueError(f'{name}: historical replay failed: {a} vs {b}')
    result = {'observed': a.tolist(), 'reference': b.tolist(), 'max_delta_mm': float(np.abs(a-b).max())}
    print(f'{name}: {a.round(6).tolist()} PASS (<0.001 mm)', flush=True)
    return result


def load(device):
    sys.path.append(str(safe(STAGE2B)))
    from guard_and_io import load_history
    from root_budget_audit import budgets, root_predict
    h = load_history(device)
    gt, pred = h['gt'][..., 0, :], h['root']
    root_error = lambda ids, r: (r-gt[ids]).norm(dim=-1).mean((1, 2))
    h['replay']['ours_v2'] = check('ours_v2', h['replay']['ours_v2']['observed'], [223.848,180.933,112.111,97.943])
    h['replay']['A3_K9_Root'] = check('A3_K9_Root', [root_error(list(range(30)), h['a3']).mean().item(),
                                root_error(list(range(20,30)), h['a3'][20:]).mean().item()], [154.534,178.855])
    one, nine = {}, {}
    for room_id, room in enumerate(ROOMS):
        f = h['folds'][room]
        one[room] = torch.cat([root_error(q, r) for q, r in f['gpr'].values()])
        errors = []
        for k, _, pairs, q in budgets(range(10*room_id,10*room_id+10)):
            if k != 9:
                continue
            s, a = pairs.T
            resid = gt[s,a]-pred[s,a]
            d = resid.mean((0,1))-f['prior']
            shift = f['prior']+(1-(f['variance']/len(set(s)))/(d.square()+1e-12)).clamp(0,1)*d
            r = pred[q]+shift+root_predict(h['f3'][s,a],resid-shift,h['f3'][q],f['config']['models']['GPR_Gated']['params'],'GPR_Gated')
            errors.append(root_error(q, r))
        nine[room] = torch.cat(errors)
    for label, values, ref in [('GPR_1x27',one,[179.779,206.371]),('GPR_9x3',nine,[159.516,179.032])]:
        h['replay'][label] = check(label, [torch.cat(list(values.values())).mean().item(), values['E03'].mean().item()],ref)
    pf = json.loads(safe(PROBE_F/'summary.json').read_text(encoding='utf8'))
    h['upper_params'] = {r: pf['calibration'][r]['features']['F3']['k9']['Nystrom_GPR'] for r in ROOMS}
    return h

