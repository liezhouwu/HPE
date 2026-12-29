"""Stage 2B orchestration, strictly separated fit, calibration, and query episodes."""
import numpy as np
import torch
from time import perf_counter
from guard_and_io import ROOMS, rows, METRICS
from proto_routing import bank,decode,fit_mixture,mix,anchor_proto,pool,blend,propagate,tune_tier
from root_budget_audit import evaluate as root_budget,score_root

MIX=(0.,.25,.5,.75,1.)


def run(h,tr,ids,smoke,progress):
    gt,r0,hz=[h[k] for k in ('gt','root','v2')]; device=gt.device
    book={}; calibration={}; ranks={}; timings={}
    def put(name,query,value,anchor=None):
        arr=value.detach().cpu().numpy() if torch.is_tensor(value) else value
        book.setdefault(name,[]).append((list(map(int,query)),arr,anchor))
    def score(name,q,r,rel,p=None,anchor=None):
        v=h['metric'](gt[q],r,rel)
        if p is not None:
            p=p.reshape(len(q),27,27); y=torch.arange(27,device=device)[None,:,None]
            order=p.topk(3,dim=-1).indices
            ext=torch.stack(((order[...,:1]==y).float().mean((1,2)),(order==y).any(-1).float().mean(-1),
                             -(p*p.clamp_min(1e-12).log()).sum(-1).mean(-1)),dim=1)
        else: ext=v.new_full((len(q),3),float('nan'))
        put(name,q,torch.cat((v,ext),dim=1),anchor)
    def route(name,q,r,z,b,anchor=None):
        rel,p=decode(z,b); score(name,q,r,rel.reshape(len(q),27,17,3),p,anchor)
    def source_pack(z,v,b,people):
        return z,v,b,gt[people].reshape(-1,50,17,3)
    def calibrate_cv(tag,fit,logs,folds):
        packets=[]
        for j,val in enumerate(folds):
            val=list(map(int,val)); a=[i for i in fit if i not in val]
            if not a or set(a)&set(val) or not set(val)<=set(fit): raise ValueError('Invalid nested split')
            b=bank(gt,a); m=tr.fit(f'{tag}_cv{j}',a,b); _,z=tr.infer(m,val)
            packets.append(source_pack(z,logs[rows(val)],b,val))
        if not packets: return (0.,1.),(.5,1.),1
        single,ms=fit_mixture(packets,(0.,)); dual,md=fit_mixture(packets,MIX)
        return single,dual,int(md<ms)
    for ri,room in enumerate(ROOMS):
        target=[i for i in ids if i//10==ri]; src=[i for i in ids if i//10!=ri]
        source_groups=[[i for i in src if i//10==j] for j in range(3) if j!=ri]
        fold=h['folds'][room]; iz=torch.zeros_like(hz); iz[fold['source']]=fold['inner']
        start=perf_counter(); cfg=calibration[room]={}
        # Each shard lies in one source room. Its archived teacher saw only
        # the opposite source room, never this validation room or outer target.
        parts=[v for people,n in zip(source_groups,(2,2) if smoke else (2,3)) for v in np.array_split(people,n) if len(v)]
        c1,c2,_=calibrate_cv(room+'_loro',src,iz,parts); cfg['zero_shot']={'single':c1,'dual':c2,'inner_folds':len(parts)}
        b=bank(gt,src); model=tr.fit(room+'_loro',src,b); E,Z=tr.infer(model,target)
        z1,z2=mix(Z,hz[rows(target)],c1),mix(Z,hz[rows(target)],c2)
        score('Z0_ours_v2',target,r0[target],h['rel'][target],hz[rows(target)].softmax(-1))
        route('Z1_P4_ZeroShot',target,r0[target],z1,b); route('Z2_DualFusion_P4_V2',target,r0[target],z2,b)
        _,sh=tr.infer(model,target,shuffle=True); route('Z1_P4_ZeroShot/time_block_shuffle',target,r0[target],mix(sh,hz[rows(target)],c1),b)
        timings[room+'/loro']=perf_counter()-start; progress(room+' LORO',ri+1,3)
        start=perf_counter(); kcfg={}
        for q in target:
            fit=[i for i in target if i!=q]; bq=bank(gt,fit)
            parts=[s for s in np.array_split(fit,3) if len(s) and len(s)<len(fit)]
            a1,a2,choose=calibrate_cv(f'{room}_k9_s{q+1:02d}',fit,hz,parts)
            mq=tr.fit(f'{room}_k9_s{q+1:02d}',fit,bq); _,qz=tr.infer(mq,[q]); qh=hz[rows([q])]
            p1,p2=mix(qz,qh,a1),mix(qz,qh,a2)
            route('O1_K9_P4_Proto',[q],r0[[q]],p1,bq); route('O2_K9_Dual_P4_V2_Proto',[q],r0[[q]],p2,bq)
            route('O3_K9_Composite_Oracle',[q],h['a3'][[q]],p2 if choose else p1,bq)
            kcfg[f'S{q+1:02d}']=dict(single=a1,dual=a2,inner_folds=len(parts),composite='O2' if choose else 'O1')
        cfg['oracle']=kcfg; timings[room+'/oracle']=perf_counter()-start; progress(room+' Oracle',ri+1,3)
        start=perf_counter(); donor=[]
        for j,validation in enumerate(source_groups):
            fitting=source_groups[1-j]; sb=bank(gt,fitting)
            smodel=tr.fit(f'{room}_tier_source{j}',fitting,sb); se,sz=tr.infer(smodel,validation)
            sh=iz[rows(validation)]; donor.append((validation,se,sz,sh,sb))
        cfg['tier']={}
        for tag,tc,z in [('P4',c1,z1),('Dual',c2,z2)]:
            def build_fetch(people,e,z):
                table={j:(a,b) for j,a,b in zip(people,e.reshape(len(people),27,128),z.reshape(len(people),27,27))}
                return lambda i:table[i]
            calibration_episodes=[(v,build_fetch(v,se,mix(sz,sh,tc)),sb,gt) for v,se,sz,sh,sb in donor]
            conf=tune_tier(calibration_episodes,smoke); cfg['tier'][tag]=conf
            get=build_fetch(target,E,z)
            w,steps,alpha=conf['t2']; ct=(alpha,*conf['t1'][1:])
            for anchor in target:
                ebids,eb=fold['eb'][anchor]; gids,gpr=fold['gpr'][anchor]
                if ebids!=gids: raise ValueError('Root query mismatch')
                qs=[q for q in target if q!=anchor]; select=[ebids.index(q) for q in qs]
                if tag=='P4':
                    score('Baseline_3D_EB',qs,eb[select],h['rel'][qs],None,anchor)
                    score('GPR_Gated_F3_1Subj',qs,gpr[select],h['rel'][qs],None,anchor)
                for shuffled in (False,True):
                    p=anchor_proto(get,anchor,shuffled); suffix='/calib_label_shuffle' if shuffled else ''
                    u=pool(get,target,anchor,qs[0],True)
                    p_trans=propagate(p,u,ct,w,steps)
                    p_unbal=propagate(p,u,ct,w,steps,False) if not shuffled else None
                    for q,k in zip(qs,select):
                        inductive=pool(get,target,anchor,q,False)
                        pp=propagate(p,inductive,ct,w,steps)
                        qe,qz=get(q)
                        logits=blend(qe,qz,p,conf['t1'])
                        for arm,rr in [('EB',eb),('GPR',gpr)]:
                            route(f'T1_{tag}_ProtoBlend/{arm}'+suffix,[q],rr[k:k+1],logits,b,anchor)
                        for tier,proto in [('Transductive_9Subj',p_trans),('Inductive_8Subj',pp),('Transductive_NoBalance',p_unbal)]:
                            if proto is not None:
                                route(f'T2_{tier}/{tag}'+suffix,[q],gpr[k:k+1],blend(qe,qz,proto,ct),b,anchor)
        timings[room+'/tier']=perf_counter()-start; progress(room+' Tier1/2',ri+1,3)
        start=perf_counter(); ranks[room]={}
        def root_put(name,q,v,fold,rank):
            out=v.new_full((len(q),10),float('nan')); out[:,1]=v[:,0]; out[:,4:7]=v[:,1:]
            put(name,q,out); ranks[room].setdefault(name,[]).append(dict(fold=fold,rank=rank))
        root_budget(h,target,room,root_put)
        ref=h['historical_upper']['by_subject']
        for q in target:
            raw=ref[f'S{q+1:02d}']; v=np.full((1,10),np.nan); v[0,1]=raw['root_err_mm']; v[0,4:7]=np.square(raw['root_rmse_xyz_mm']); put('Upper_Nystrom_GPR_F3_243', [q],v)
        timings[room+'/root']=perf_counter()-start; progress(room+' Root budget',ri+1,3)
    return book,calibration,ranks,timings
