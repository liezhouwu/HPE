"""Strict recording scope and read-only historical replay."""
import json
import os
import re
import sys
from pathlib import Path
import importlib.util
import numpy as np

BENCH_ROOT=Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI=BENCH_ROOT/'gemini'
DATA_ROOT=Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON=Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT=GEMINI/'V4_Stage2B_CleanComplexTF_ProtoAudit'
PF=GEMINI/'V4_ProbeF_FewShotCKM'
SA=GEMINI/'V4_Stage2A_InRoomNeuralAudit'
RAW=GEMINI/'V4_RawCSISignalAudit'
ROOMS=('E01','E02','E03'); KEYS=np.array([(r,f'S{s+1:02d}',f'A{a+1:02d}') for s in range(30) for a in range(27) for r in [ROOMS[s//10]]])
ROOM,PERSON,ACTION=KEYS.T
SID=np.repeat(np.arange(30),27); LABEL=np.tile(np.arange(27),30)
FRAMES=np.linspace(10,285,50,dtype=int)
METRICS=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
FORBIDDEN=re.compile(r'(?<![A-Z0-9])(?:E04|S(?:3[1-9]|40))(?![A-Z0-9])|env_lag4|csi_cache',re.I)


def guard(path):
    if FORBIDDEN.search(str(path)): raise ValueError(f'Forbidden path: {path}')
    return Path(path)


def safe(path):
    path=guard(path)
    if guard(path.resolve(strict=True))!=path: raise ValueError(f'Redirected input: {path}')
    return path


def output(path):
    path=guard(path)
    if OUT not in path.parents or guard(path.resolve())!=path: raise ValueError(f'Unsafe output: {path}')
    return path


def atomic(path,fun):
    path=output(path); temp=output(path.with_suffix(path.suffix+'.tmp'))
    with temp.open('wb') as f: fun(f)
    temp.replace(path)


def save(name,obj):
    atomic(OUT/name,lambda f:f.write((json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode('utf8')))


def open_hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)): return
    path=guard(os.fsdecode(args[0]))
    if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
        resolved=guard(path.resolve())
        if (GEMINI in resolved.parents or DATA_ROOT in resolved.parents) and OUT not in resolved.parents:
            raise ValueError(f'Historical or data write: {resolved}')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,safe(path))
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def rows(ids):
    ids=np.asarray(ids,dtype=int)
    if not len(ids) or not np.isin(ids,np.arange(30)).all() or len(ids)!=len(np.unique(ids)):
        raise ValueError('Invalid subject set')
    return (ids[:,None]*27+np.arange(27)).reshape(-1)


def check(name, observed, reference):
    a=np.atleast_1d(np.asarray(observed,float)); b=np.atleast_1d(np.asarray(reference,float))
    if a.shape!=b.shape or not np.all(np.abs(a-b)<.05): raise ValueError(f'{name} replay mismatch: {a} vs {b}')
    print(f'{name}: {a.round(6).tolist()} PASS',flush=True)
    return dict(observed=a.tolist(),reference=b.tolist(),max_delta_mm=float(np.max(np.abs(a-b))))


def load_history(device):
    import torch
    sys.path.append(str(safe(PF)))
    import pose
    import metrics
    from root_budget_audit import root_predict
    data=pose.history.load()
    gt=torch.as_tensor(data['gt'],device=device,dtype=torch.float32).reshape(30,27,50,17,3)
    frozen=torch.as_tensor(data['frozen']['ours_v2'],device=device,dtype=torch.float32).reshape_as(gt)
    r0=frozen[...,0,:].contiguous(); rel0=(frozen-r0.unsqueeze(-2))[:,:,0].contiguous()
    pose_values=lambda t,r,p: metrics.pose_metrics(t,r,p if p.ndim==t.ndim else p.unsqueeze(-3).expand_as(t))
    replay={'ours_v2':check('ours_v2',pose_values(gt,r0,rel0).mean(0)[:4].tolist(),[223.848,180.933,112.111,97.943])}
    with np.load(safe(PF/'cache/ckm_E01_E03.npz'),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],KEYS); np.testing.assert_array_equal(z['frames'],FRAMES)
        if z['version'].item()!='ckm-packet31-v1' or not z['done'].all(): raise ValueError('Incomplete F3 cache')
        f1,f3=[torch.as_tensor(z[k],device=device).reshape(30,27,50,-1) for k in ('F1','F3')]
    if f1.shape[-1]!=171 or f3.shape[-1]!=168 or not torch.isfinite(f3).all(): raise ValueError('Invalid F3/F1')
    spa=torch.cat((f3,f1),dim=-1); del f1
    neural=module('stage2a_neural_readonly',SA/'neural.py'); a3=torch.empty_like(r0)
    with torch.no_grad():
        for i in range(30):
            fit=[j for j in range(i//10*10,i//10*10+10) if j!=i]
            v=spa[fit].flatten(0,1); mu=v.mean((0,1)); sd=v.std((0,1),correction=0).clamp_min(1.e-6)
            model=neural.DualStream().to(device).eval()
            ck=safe(SA/'checkpoints'/f'{ROOMS[i//10]}_A3_K9_DualStream_ResV2_S{i+1:02d}.pt')
            model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
            # Same arithmetic and reduction order as Stage 2A, no dynamic input to this head.
            center=(gt[fit].reshape(-1,50,17,3)/1000.)[...,0,:].mean((0,1))*1000.
            a3[i]=(center/1000.+model.root_head(model.spatial((spa[i]-mu)/sd)))*1000.
    del spa
    replay['A3_K9_Root']=check('A3_K9_Root',(a3-gt[...,0,:]).norm(dim=-1).mean().item(),154.534)
    pf=json.loads(safe(PF/'summary.json').read_text(encoding='utf8'))
    # F3 duplicating each clip time mean is precisely the Probe F feature view.
    f3=torch.cat((f3,f3.mean(-2,keepdim=True).expand_as(f3)),dim=-1)
    fold_data={}; eb_vals=[]; gpr_vals=[]; hz=torch.empty((810,27),device=device)
    for room in ROOMS:
        target,source=pose.views(data,np.arange(810),room,device)
        _,prior,var=pose.geometry(list(source.values()))
        _,shift,_=pose.offsets(target,prior,var)
        ids=list(map(int,target.ids)); gpr={}; eb={}
        cfg=pf['calibration'][room]['features']['F3']
        for a,j in enumerate(ids):
            qi=[q for q in ids if q!=j]; ql=[ids.index(q) for q in qi]
            base=r0[qi]+shift[a]; eb[j]=(qi,base)
            y=gt[j,...,0,:]-r0[j]-shift[a]
            pred=base+root_predict(f3[j],y,f3[qi],cfg['models']['GPR_Gated']['params'],'GPR_Gated')
            gpr[j]=(qi,pred)
            eb_vals.append(pose_values(gt[qi],base,rel0[qi])); gpr_vals.append((pred-gt[qi,...,0,:]).norm(dim=-1).mean((1,2)))
        fold=data['folds'][room]
        hz[fold['held']]=torch.as_tensor(fold['target']['Fused'],device=device,dtype=hz.dtype)
        fold_data[room]=dict(eb=eb,gpr=gpr,prior=prior,variance=var,config=cfg,
                             inner=torch.as_tensor(fold['inner']['Fused'],device=device,dtype=torch.float32),
                             source=fold['source'],held=fold['held'])
    replay['Baseline_3D_EB']=check('Baseline_3D_EB',torch.cat(eb_vals).mean(0)[:4].tolist(),[225.166,182.908,112.111,97.943])
    replay['GPR_Gated_F3_1Subj']=check('GPR_Gated/F3 1Subj',torch.cat(gpr_vals).mean().item(),179.779)
    if abs((hz.argmax(1)==torch.as_tensor(LABEL,device=device)).float().mean().item()-.2790123457)>1.e-7:
        raise ValueError('Frozen classification replay mismatch')
    return dict(gt=gt,root=r0,rel=rel0,a3=a3,folds=fold_data,f3=f3,v2=hz,replay=replay,metric=pose_values,
                historical_upper=pf['scores']['Upper/Nystrom_GPR/F3'])

