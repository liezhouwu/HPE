"""Balanced evaluation, imbalanced stress tests, and fixed-source selection."""
import numpy as np
from scipy.special import softmax

from alignment import (METHODS, POOLS, align, apply_stats, fit_c, standardize,
                       stress_indices, target_features)
from audit_common import (ACTIONS, BRANCHES, FRAMES, KEYS, LABEL, METRICS, OUT, PERSON, ROOM,
                          TF_FEATURES, branch_logits, classify, collect, dividends, json_read, load,
                          route, save_json, write)
from report_h2c import render

BASE = 'ours_v2'
CONST = 'const_sentinel'


def key(method,branch):
    return f'{method}/{branch}'


def candidate_outputs(fold, protocol, clipped, features):
    """Inputs for the target pool are logits, spectra statistics and subject IDs."""
    idx = fold['held'][clipped]
    subjects = PERSON[idx]
    out = {}
    for branch in BRANCHES:
        z = fold['target'][branch][clipped]
        std = fold['inner'][branch].std(0)
        for method in METHODS:
            out[key(method,branch)] = align(z,subjects,protocol,method,std)
    if features is not None:
        w = fold['c']['weight']
        x = features[idx]
        out.update({key('C',b):v for b,v in branch_logits(fold['target']['SpecCNN'][clipped],
                    target_features(x,subjects,protocol)@w,fold['cfg']['fusion']['alpha']).items()})
        c0 = standardize(x,features[fold['source']])@w
        out[key('C-source-normalized','TF105')] = c0
        out[key('C-source-normalized','Fused')] = branch_logits(fold['target']['SpecCNN'][clipped],
                                             c0,fold['cfg']['fusion']['alpha'])['Fused']
    return out


def select_source(fold, protocol):
    source = fold['source']
    result = {}
    for branch in BRANCHES:
        z = fold['inner'][branch]
        scale = z.std(0)
        for method in METHODS:
            adapted = np.empty_like(z,dtype=np.float64)
            for room in np.unique(ROOM[source]):
                query = ROOM[source]==room
                adapted[query] = align(z[query],PERSON[source][query],protocol,method,scale)
            result[key(method,branch)] = classify(softmax(adapted,axis=1),LABEL[source])['top1']
    if 'c' in fold:
        logits = branch_logits(fold['inner']['SpecCNN'],fold['c']['inner'][protocol],fold['cfg']['fusion']['alpha'])
        for branch in ('TF105','Fused'):
            result[key('C',branch)] = classify(softmax(logits[branch],axis=1),LABEL[source])['top1']
    winner = min(result,key=lambda name:(-result[name],name))
    return winner,result


def as_packet(name,z,idx,fold):
    branch = name.split('/')[-1]
    pose,p = route(z,branch,fold)
    return idx,pose,p


def wrong_stats(name,fold,source_room,features):
    method,branch = name.split('/')
    source_mask = ROOM[fold['source']]==source_room
    if method=='C':
        tf = standardize(features[fold['held']],features[fold['source'][source_mask]])@fold['c']['weight']
        return branch_logits(fold['target']['SpecCNN'],tf,fold['cfg']['fusion']['alpha'])[branch]
    return apply_stats(fold['target'][branch],fold['inner'][branch][source_mask],method,
                       fold['inner'][branch].std(0))


def compare(scores,left,right,family,metric):
    metrics = (*METRICS,'top1') if right!=CONST else METRICS
    rows = metric.paired_holm_tests(scores,[(left,right,metrics)],seed=42,draws=10_000)
    for row in rows:
        endpoint = row['metric']
        a,b = scores[left]['by_subject'],scores[right]['by_subject']
        delta = np.array([a[s][endpoint]-b[s][endpoint] for s in sorted(a)])
        wins = np.sum(delta>0) if endpoint=='top1' else np.sum(delta<0)
        row.pop('mean_delta_mm')
        row.update(family=family,mean_delta=float(delta.mean()),wins=int(wins))
    return rows


def stress(data,selections):
    records = []
    for seed in range(101,106):
        packets, subsets = {}, {}
        for i,(room,fold) in enumerate(data['folds'].items()):
            clip,reduced = stress_indices(LABEL[fold['held']],seed,i)
            idx = fold['held'][clip]
            counts = np.bincount(LABEL[idx],minlength=27)
            subsets[room] = dict(reduced=[ACTIONS[k] for k in reduced], counts=counts.tolist(),
                                 min_max_ratio=float(counts.min()/counts.max()),indices=idx.tolist())
            p = softmax(fold['target']['Fused'][clip],axis=1)
            packets.setdefault(BASE,[]).append((idx,data['frozen'][BASE][idx],p))
            for protocol in POOLS:
                out = candidate_outputs(fold,protocol,clip,data['tf'])
                chosen = selections[protocol][room]['winner']
                packets.setdefault(f'{protocol}/source-selected',[]).append(as_packet(chosen,out[chosen],idx,fold))
                for name in out:
                    if name.startswith(('A1/','A2/','B/')):
                        packets.setdefault(f'{protocol}/{name}',[]).append(as_packet(name,out[name],idx,fold))
        scores = {name:collect(rows,data,subjects=False) for name,rows in packets.items()}
        records.append(dict(seed=seed,subsets=subsets,scores=scores))
        print(f'Stress seed {seed} complete',flush=True)
    return records


def main():
    data = load()
    diagnosis = json_read(OUT/'part1_branch_diag.json')
    selections = {p:{} for p in POOLS}
    candidates = {p:{} for p in POOLS}
    selected = {p:[] for p in POOLS}
    controls = {k:[] for k in ('test_logit_shuffle','wrong_room_stats_1','wrong_room_stats_2')}
    baselines = {BASE:[],CONST:[]}
    c_log = {}
    for i,(room,fold) in enumerate(data['folds'].items()):
        source,held = fold['source'],fold['held']
        if data['tf'] is not None:
            fold['c'] = fit_c(data['tf'][source],LABEL[source],ROOM[source],PERSON[source],fold['inner']['TF105'])
            c_log[room] = {k:fold['c'][k] for k in ('alpha','scale','source_alpha_top1')}
        base_prob = softmax(fold['target']['Fused'],axis=1)
        baselines[BASE].append((held,data['frozen'][BASE][held],base_prob))
        baselines[CONST].append((held,data['frozen'][CONST][held],None))
        for protocol in POOLS:
            winner,ranking = select_source(fold,protocol)
            selections[protocol][room] = dict(winner=winner,inner_top1=ranking)
            outputs = candidate_outputs(fold,protocol,np.arange(len(held)),data['tf'])
            for name,z in outputs.items():
                candidates[protocol].setdefault(name,[]).append(as_packet(name,z,held,fold))
            selected[protocol].append(as_packet(winner,outputs[winner],held,fold))
            if protocol=='LOSO':
                perm = np.random.default_rng(42+i).permutation(len(held))
                controls['test_logit_shuffle'].append(as_packet(winner,outputs[winner][perm],held,fold))
                for j,wrong_room in enumerate(np.unique(ROOM[source]),1):
                    z = wrong_stats(winner,fold,wrong_room,data['tf'])
                    controls[f'wrong_room_stats_{j}'].append(as_packet(winner,z,held,fold))
            print(room,protocol,'source choice:',winner,round(ranking[winner],4),flush=True)
    scores = {name:collect(rows,data) for name,rows in baselines.items()}
    baseline = scores[CONST]['overall']
    def eval_rows(rows):
        result = collect(rows,data)
        result['dividend_pct'] = dividends(result['overall'],baseline,data['oracle'])
        return result
    scores.update({f'{p}/source-selected':eval_rows(rows) for p,rows in selected.items()})
    scores.update({name:eval_rows(rows) for name,rows in controls.items()})
    trials = {p:{n:eval_rows(rows) for n,rows in arms.items()} for p,arms in candidates.items()}
    tests = []
    for family,left,right in ((1,'LOSO/source-selected',BASE),(2,'LOSO/source-selected',CONST),
                              (3,'Full-Room/source-selected',BASE)):
        tests.extend(compare(scores,left,right,family,data['metric']))
    stress_results = stress(data,selections)
    output = dict(version='v3-h2c-part1-v1',rooms=list(data['folds']),n_subjects=30,n_clips=810,
                  historical_validation=data['validation'],provenance=diagnosis['provenance'],
                  branches=diagnosis['branches'],scores=scores,candidates=trials,selection=selections,
                  source_selection_criterion='Highest fold-local two-room OOF Top-1, lexicographic ties',
                  c=dict(cache=str(TF_FEATURES),executed=data['tf'] is not None,fit=c_log),
                  wrong_room_sources={r:sorted(set(ROOM[f['source']])) for r,f in data['folds'].items()},
                  stress=stress_results,tests=tests,action_static_oracle=data['oracle'])
    rows = selected['LOSO']
    idx = np.concatenate([v[0] for v in rows])
    np.testing.assert_array_equal(idx,np.arange(810))
    pred = np.concatenate([v[1] for v in rows])
    probs = np.concatenate([v[2] for v in rows])
    np.testing.assert_array_equal(pred[:,:,0,0],data['frozen'][BASE][:,:,0,0])
    np.testing.assert_allclose(probs.sum(1),1.,rtol=0,atol=1e-12)
    report = render(output)
    write(OUT/'oof_preds_best_aligned.npz',lambda f:np.savez_compressed(f,pred_xyz=pred,probs=probs,
          keys=KEYS,target_frames=FRAMES,selected_by_room=np.array([selections['LOSO'][room]['winner']
          for room in data['folds']]),rooms=np.array(list(data['folds'])),version=output['version']))
    save_json('summary.json',output)
    write(OUT/'report.md',lambda f:f.write(report.encode('utf8')))
    for n,row in scores.items():
        print(n,row['overall'],flush=True)


if __name__=='__main__':
    main()
