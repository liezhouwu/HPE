"""End-to-end nested E01–E03 evaluation, with a guarded shared deadline."""
import argparse
import json
import os
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'

from probe_protocol import ALL, METRICS, OUT, PYTHON, ROOMS, SMOKE, safe_input, write


def save(name, obj):
    write(OUT/name,lambda f:f.write(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False).encode('utf8')))


def run(smoke, workers, device_name):
    import numpy as np
    import torch
    from calibrate import EB, RAW, base_choice, k9_fit, tune_feature, tune_k9
    from metrics import Results, compare, pose_metrics
    from models import HEADS, MODELS, TIER1, TIER2, Episode, FeatureStore, Unlabeled, source_supervision
    from pose import coverage, geometry, history, offsets, views
    from spatial import FEATURES, acquire

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = torch.device(device_name)
    start = perf_counter()
    timings = {}
    def clock(name, tick):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timings[name] = perf_counter()-tick
        print(f'{name} {timings[name]:.2f}s',flush=True)

    active = SMOKE if smoke else ALL
    blocks, extraction = acquire(active,workers)
    clock('CSI features',start)
    tick = perf_counter()
    data = history.load()
    store = FeatureStore(blocks,device)
    del blocks
    clock('frozen replay',tick)
    results, f0, calibration = Results(),{},{}
    pair_keys = ('Tier1_best','Tier2_best')
    for room in ROOMS:
        tick = perf_counter()
        target, source = views(data,active,room,device)
        n = len(target.ids)
        pca, prior, var = geometry(list(source.values()))
        raw, eb, lam = offsets(target,prior,var)
        root_mode, root_valid = base_choice(source)
        shift = eb if root_mode==EB else raw
        info = dict(source_prior_mm=prior.tolist(),source_variance_mm2=var.tolist(),root_mode=root_mode,
                    source_anchor_validation=root_valid,features={}, selected={})
        calibration[room] = info
        f0[room] = coverage(target) | dict(mean_lambda=lam.mean(0).tolist(),lambda_by_anchor={
            f'S{i+1:02d}':v.tolist() for i,v in zip(target.ids,lam)})
        fixed_rel = target.rel[:,:,None].expand(n,27,50,17,3)
        zero = pose_metrics(target.gt,target.root,fixed_rel)
        for anchor in range(n):
            test = np.flatnonzero(np.arange(n)!=anchor)
            for name, correction in ((RAW,raw),(EB,eb)):
                a = pose_metrics(target.gt[test],target.root[test]+correction[anchor],fixed_rel[test],include_pa=False)
                rmse2 = (target.root[test]+correction[anchor]-target.gt[test,...,0,:]).square().mean((1,2))
                one = torch.cat((a,zero[test,3:4],rmse2),dim=-1)
                results.insert(room,name,target.ids[anchor],target.ids[test],one)
        results.insert(room,'ours_v2',-1,target.ids,zero)
        clock(room+' F0',tick)
        fold_get = {}
        source_get = np.concatenate([a.ids for a in source.values()])
        for feature in FEATURES:
            tick = perf_counter()
            cfg,bundles = tune_feature(store,source,feature,root_mode)
            cfg['k9'] = tune_k9(bundles,cfg['models']['Ridge']['params'])
            info['features'][feature] = cfg
            get = store.view(source_get,feature)
            fold_get[feature] = get
            pool = Unlabeled(get,target.ids)
            aligned_source = source_supervision(get,list(source.values()),pca)
            clock(room+' '+feature+' source calibration',tick)
            tick = perf_counter()
            for method in MODELS:
                cfgm = cfg['models'][method]
                for anchor in range(n):
                    episode = Episode(get,target,anchor,pca,eb if method in ('GPR_Gated','EA_GPR') else shift,
                                      cfg['weight_b2'],method,pool=pool if method in TIER2 else None,source=aligned_source)
                    f = episode.fit(cfgm['params'])
                    test = [i for i in range(n) if i!=anchor]
                    outputs = [f(target,q) for q in test]
                    root = torch.stack([x for x,_ in outputs])
                    rel = torch.stack([torch.stack(x) for _,x in outputs]).transpose(0,1)
                    values = pose_metrics(target.gt[test],root,rel)
                    for i,head in enumerate(HEADS):
                        results.insert(room,f'{method}/{feature}/{head}',target.ids[anchor],target.ids[test],values[i])
            for method,config in cfg['k9'].items():
                for test in range(n):
                    root,rel = k9_fit(get,target,test,pca,prior,var,config,method)
                    results.insert(room,f'Upper/{method}/{feature}',-1,target.ids[[test]],
                                   pose_metrics(target.gt[test],root,rel)[None])
            clock(room+' '+feature+' target evaluation',tick)
        tick = perf_counter()
        pool_cache = {}
        for alias, choices in zip(pair_keys,(TIER1,TIER2)):
            def validation(config):
                return info['features'][config[0]]['models'][config[1]]['source_abs_mm']
            feature,method = min(((f,m) for f in FEATURES for m in choices),key=validation)
            get = fold_get[feature]
            cfg = info['features'][feature]
            opt = cfg['models'][method]
            info['selected'][alias] = dict(feature=feature,method=method,head=opt['head'])
            for record in results.rows[f'{method}/{feature}/{opt["head"]}']:
                if record[0]==room:
                    results.rows.setdefault(alias,[]).append(record)
            head_index = HEADS.index(opt['head'])
            pool = Unlabeled(get,target.ids) if method in TIER2 else None
            aligned_source = source_supervision(get,list(source.values()),pca)
            rng = np.random.default_rng(42)
            shuffled = rng.permutation(27)
            frames = rng.random((27,50)).argsort(axis=1)
            for anchor in range(n):
                test_ids = [i for i in range(n) if i != anchor]
                selected_shift = eb if method in ('GPR_Gated','EA_GPR') else shift
                for name, cfgorder in (('clip_label_shuffle',shuffled),('frame_shuffle',None)):
                    ep = Episode(get,target,anchor,pca,selected_shift,cfg['weight_b2'],method,
                                 pool=pool,source=aligned_source,order=cfgorder)
                    infer = ep.fit(opt['params'])
                    pred = [infer(target,test,permutation=frames if name=='frame_shuffle' else None) for test in test_ids]
                    values = pose_metrics(target.gt[test_ids],torch.stack([x for x,_ in pred]),
                                          torch.stack([r[head_index] for _,r in pred]))
                    results.insert(room,f'{alias}/{name}',target.ids[anchor],target.ids[test_ids],values)
                if alias=='Tier2_best':
                    for test in test_ids:
                        support_id, query_id = int(target.ids[anchor]),int(target.ids[test])
                        keep = [int(i) for i in target.ids if i not in (support_id,query_id)]
                        # Exclusion fits use only other subjects' unlabeled rows. Support is used as labeled data.
                        if len(keep)!=n-2:
                            raise ValueError('Unexpected unlabeled membership')
                        key = tuple(keep)
                        if key not in pool_cache:
                            pool_cache[key] = Unlabeled(get,key,forbidden=(support_id,query_id))
                        ep = Episode(get,target,anchor,pca,selected_shift,cfg['weight_b2'],method,
                                     pool=pool_cache[key],source=aligned_source)
                        r,rel = ep.fit(opt['params'])(target,test)
                        results.insert(room,'Tier2_Inductive_Unlabeled_Check',support_id,[query_id],
                                       pose_metrics(target.gt[test],r,rel[head_index])[None])
            for donor in source.values():
                donor_raw,donor_eb,_ = offsets(donor,prior,var)
                donor_shift = donor_eb if root_mode==EB or method in ('GPR_Gated','EA_GPR') else donor_raw
                for subject in range(len(donor.ids)):
                    ep = Episode(get,donor,subject,pca,donor_shift,cfg['weight_b2'],method,
                                 pool=pool,source=aligned_source)
                    f = ep.fit(opt['params'])
                    pred = [f(target,q) for q in range(n)]
                    values = pose_metrics(target.gt,torch.stack([r for r,_ in pred]),torch.stack([x[head_index] for _,x in pred]))
                    results.insert(room,f'{alias}/cross_room_donor',-1,target.ids,values)
        clock(room+' controls',tick)
    tick = perf_counter()
    scores = results.summary()
    for k in (*pair_keys,RAW,EB,'Tier2_Inductive_Unlabeled_Check'):
        if set(scores[k]['trials_by_subject'].values())!={len(active)//81-1}:
            raise ValueError(f'Incorrect anchor coverage for {k}')
    comparison = {}
    panel_a = [(f'{method}/{feature}/B1+B2',EB) for method in ('Ridge','EA_Ridge') for feature in FEATURES]
    panel_b = [(alias,ref) for alias in (*pair_keys,'Tier2_Inductive_Unlabeled_Check') for ref in (RAW,EB)]
    panel_b += [(k,k+'/cross_room_donor') for k in pair_keys]
    panel_b += [('Tier2_Inductive_Unlabeled_Check','Tier2_best/cross_room_donor')]
    panel_c = [('Tier2_best','Tier1_best')]
    panel_d = [(k,f'{k}/{control}') for k in pair_keys for control in ('clip_label_shuffle','frame_shuffle')]
    for key, pairs in zip('ABCD',(panel_a,panel_b,panel_c,panel_d)):
        comparison[key] = compare(data['metric'],scores,pairs)
    def gain(left,right,field):
        return scores[left]['overall'][field]-scores[right]['overall'][field]
    anchors = {}
    for alias in pair_keys:
        values = scores[alias]['by_anchor']
        absolute = {s:v['abs_mpjpe_mm'] for s,v in values.items()}
        bad = max(absolute,key=absolute.get)
        excess = {s:v-scores[EB]['by_anchor'][s]['abs_mpjpe_mm'] for s,v in absolute.items()}
        worst = max(excess,key=excess.get)
        anchors[alias] = dict(mean=float(np.mean(list(absolute.values()))),median=float(np.median(list(absolute.values()))),
                              sd=float(np.std(list(absolute.values()))),worst=bad,worst_abs_mm=absolute[bad],
                              worst_vs_eb=worst,max_degradation_mm=excess[worst])
    upper = min((k for k in scores if k.startswith('Upper/')),key=lambda k:scores[k]['overall']['abs_mpjpe_mm'])
    strongest = min(pair_keys,key=lambda k:scores[k]['overall']['abs_mpjpe_mm'])
    def passed(alias):
        return any(r['left']==alias and r['right']==EB and r['metric']=='abs_mpjpe_mm'
                   and r['mean_delta_mm']<0 and r['p_holm']<.05 for r in comparison['B'])
    independent = scores['Tier2_Inductive_Unlabeled_Check']['overall']['abs_mpjpe_mm']
    route = 1 if passed('Tier1_best') else 2 if passed('Tier2_best') and independent<scores[EB]['overall']['abs_mpjpe_mm'] else 3
    decision = dict(go=route in (1,2),route=route,strongest=strongest,upper=upper,
                    gap_root_mm=gain(strongest,upper,METRICS[1]),gap_rel_mm=gain(strongest,upper,METRICS[2]))
    clock('aggregation and tests',tick)
    return dict(smoke=smoke,subjects=len(active)//27,recordings=len(active),device=str(device),f0=f0,
                cache=extraction,baseline_validation=data['validation'],scores=scores,calibration=calibration,
                tests=comparison,safety=anchors,decision=decision,timings=timings,wall_seconds=perf_counter()-start)


def main():
    import numpy as np
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',choices=('smoke','full'))
    cli.add_argument('--prepare-cache',action='store_true')
    cli.add_argument('--resume-smoke',action='store_true')
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--workers',type=int,default=8)
    args = cli.parse_args()
    if args.stage:
        result = run(args.stage=='smoke',args.workers,args.device)
        save('smoke_summary.json' if result['smoke'] else 'summary.json',result)
        print(f"{args.stage} evaluation in {result['wall_seconds']:.1f}s",flush=True)
        return 0
    start = perf_counter()
    if args.prepare_cache:
        from spatial import acquire
        _, timing = acquire(SMOKE,args.workers)
        save('cache/smoke_extract.json',timing)
        return 0
    def read(name):
        return json.loads(safe_input(OUT/name).read_text(encoding='utf8'))
    prior_path = OUT/'cache/smoke_extract.json'
    prior = read('cache/smoke_extract.json')['seconds'] if prior_path.is_file() else 0.
    if args.resume_smoke:
        smoke = read('smoke_summary.json')
        if not smoke['smoke'] or smoke['recordings'] != 243:
            raise ValueError('Invalid smoke result')
        prior += smoke['wall_seconds']
    elapsed = {}
    commands = [('tests',[OUT/'tests/test_probe_f_hygiene.py'])]
    commands += [(s,[OUT/'run_probe_f.py','--stage',s,'--device',args.device,'--workers',str(args.workers)])
                 for s in (('full',) if args.resume_smoke else ('smoke','full'))]
    for stage,options in commands:
        tick = perf_counter()
        left = 480-prior-(tick-start)
        print(f'{stage} budget {left:.1f}s',flush=True)
        if left<=0:
            return 124
        try:
            subprocess.run([str(PYTHON),'-B','-u',*map(str,options)],timeout=left,check=True)
        except subprocess.TimeoutExpired:
            print(f'{stage} exceeded the 480 second shared budget',flush=True)
            return 124
        elapsed[stage] = perf_counter()-tick
        if stage=='smoke':
            current = read('smoke_summary.json')
            scale = (10*9)/(3*2)
            learned = current['wall_seconds']-current['cache']['seconds']
            print(f'Conservative full-fit projection {learned*scale:.1f}s plus raw feature extraction',flush=True)
    from report import publish
    trial = dict(limit_seconds=480,prior_seconds=prior,stage_seconds=elapsed,total_seconds=prior+perf_counter()-start)
    save('run_timing.json',trial)
    publish(read('summary.json'),read('smoke_summary.json'),trial)
    return 0


if __name__ == '__main__':
    sys.exit(main())
