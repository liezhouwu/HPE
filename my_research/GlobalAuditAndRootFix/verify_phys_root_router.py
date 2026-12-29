"""Frozen relative outputs plus source-only P1 root hyperparameter selection."""
import sys
from itertools import product
from scipy.special import softmax
from metrics_and_stats import *

# Only definition imports; the historical CLI is never executed.
sys.path.insert(0,str(C2))
from routing import prototypes, inner_groups, relative, assemble
sys.path.pop(0)
TEMPS=(.5,1.,1.5,2.,3.); GAMMAS=(0.,.2,.4,.6,.8,1.)
VARIANTS=('V0_legacy_mse','V1_ruleA_mse','V2_ruleA_l2_fullgrid','V3_ruleA_l2_reuseTrel','V4_ruleA_mae_reuseTrel')


def variance_ratio(root,room,subject,action):
    assert len(np.unique(room))==2
    rm={r:root[room==r].mean(0) for r in np.unique(room)}
    sm={s:root[subject==s].mean(0) for s in np.unique(subject)}
    room_effect=np.array([rm[r]-root.mean(0) for r in room]); subj=np.array([sm[s]-rm[r] for s,r in zip(subject,room)])
    center=root-np.array([sm[s] for s in subject]); aa={a:center[action==a].mean(0) for a in np.unique(action)}
    am=np.array([aa[a] for a in action]); spot=center-am
    v=np.stack([np.mean(x*x,axis=0) for x in (room_effect,subj,am,spot)])
    np.testing.assert_allclose(v.sum(0),root.var(0),atol=1e-6,rtol=0)
    return dict(room=v[0].tolist(),subject=v[1].tolist(),action_main=v[2].tolist(),spot=v[3].tolist(),ratio=(v[2]/(v[0]+1e-8)).tolist())


def prob(z,t):
    p=softmax(z/t,axis=1); c=np.clip(1+(p*np.log(p+1e-12)).sum(1)/np.log(27),0,1); c[np.ptp(p,axis=1)==0]=0
    return p,c


def residuals(z,groups,temps):
    d={}
    for t in temps:
        rot=[]
        for pos,(base,bank,*_),_,target in groups:
            p,c=prob(z[pos],t); rot.append((base-target,c[:,None]*(p@bank)))
        zero,out=(np.concatenate(x) for x in zip(*rot))
        for g in GAMMAS: d[t,g]=zero+g*out
    return d


def select(z,groups,locked):
    # Fused logits are already on the relative head's calibrated scale (effective T_rel=1).
    d=residuals(z,groups,TEMPS); par=list(d)
    v0=tuple(min(par,key=lambda q:(np.mean(d[q][:,i]**2),*q)) for i in range(3))
    v1=tuple((.5,0.) if l else v0[i] for i,l in enumerate(locked))
    def choices(i,reuse):
        return [(1. if reuse else max(TEMPS),0.)] if locked[i] else [q for q in par if not reuse or q[0]==1.]
    def joint(reuse):
        choices_by_axis=[choices(i,reuse) for i in range(3)]
        best=float('inf'); candidates=[]
        # Evaluate coordinate combinations jointly, including locked residual contributions.
        y=np.stack([d[q][:,1]**2 for q in choices_by_axis[1]])
        z=np.stack([d[q][:,2]**2 for q in choices_by_axis[2]])
        yz=y[:,None,:]+z[None,:,:]
        for qx in choices_by_axis[0]:
            value=np.sqrt(d[qx][:,0]**2+yz).mean(2); best=min(best,float(value.min())); candidates.append(value)
        def prefer(p):
            return (-sum(t for t,g in p),-sum(g for t,g in p),tuple((-t,-g) for t,g in p))
        tied=[]
        for qx,v in zip(choices_by_axis[0],candidates):
            for i,k in np.argwhere(v<=best+.05+1e-12):
                p=(qx,choices_by_axis[1][i],choices_by_axis[2][k]); tied.append((prefer(p),float(v[i,k]),p))
        return min(tied)[-1]
    def mae(i):
        pool=choices(i,True); vals=[(float(np.abs(d[q][:,i]).mean()),q) for q in pool]; best=min(e for e,_ in vals)
        return max(q for e,q in vals if e<=best+.05+1e-12)
    values=(v0,v1,joint(False),joint(True),tuple(mae(i) for i in range(3)))
    return {name:dict(axis=[dict(T=t,gamma=g) for t,g in p],
                  oof_l2_mm=float(np.linalg.norm(np.column_stack([d[q][:,i] for i,q in enumerate(p)]),axis=1).mean()),
                  oof_mae_xyz_mm=[float(np.abs(d[q][:,i]).mean()) for i,q in enumerate(p)]) for name,p in zip(VARIANTS,values)}


def inputs():
    v=read_json(V1/'unified_dual_head_E01_E03.json'); a=read_json(C1/'step20c1_E01_E03.json'); b=read_json(C2/'step20c2_E01_E03.json')
    for j in (v,a,b): assert tuple(j['protocol']['rooms'])==ROOMS; np.testing.assert_array_equal(j['protocol']['target_frames'],FRAMES)
    data={m:{} for m in OURS}
    with archive(OLD) as hst:
        check_keys(hst['keys'],KEYS); assert hst['version'].item()=='global-root-v2'
        meta=json.loads(hst['meta'].item())
        for r in ROOMS:
            f,s,h=fold(r); old=meta[r]['params']; old_t=old['tf105']['T']
            for key,ids in [('fit',f),('source',s),('held',h)]: np.testing.assert_array_equal(meta[r][key],ids)
            rawtf=[hst[f'{k}_tf_{r}'][ix]*old_t for k,ix in [('oof',s),('held',h)]]
            data['v1'][r]=dict(oof=hst[f'oof_fused_{r}'][s],held=hst[f'held_fused_{r}'][h],members=None,gamma=old['fusion']['gamma0'],legacy=v['folds'][r]['axis_Tgrid'])
            for m in OURS[1:]:
                cfg=a['folds'][m][r] if m=='freqtime_mix' else b['primary'][m]['folds'][r]['calibration']
                with archive(arm_path(m,r)) as z:
                    check_keys(z['source_keys'],KEYS[s]); check_keys(z['held_keys'],KEYS[h]); assert z['epochs'].item()==80 and not z['smoke'].item()
                    np.testing.assert_array_equal(z['held_member_seeds' if m=='freqtime_mix' else 'seeds'],[42,43,44]); np.testing.assert_array_equal(z['target_frames'],FRAMES)
                    members=z['held_cnn_members']; oof=z['oof_cnn']; avg=z['held_cnn_mean']
                assert members.shape==(3,270,27) and oof.shape==(540,27); np.testing.assert_array_equal(members.mean(0),avg)
                al=cfg['fusion']['alpha']; t=cfg['cnn']['T']; tf_t=cfg['tf']['T']
                merge=lambda z,tf:al*z/t+(1-al)*tf/tf_t
                data[m][r]=dict(oof=merge(oof,rawtf[0]),held=merge(avg,rawtf[1]),members=merge(members,rawtf[1]),gamma=cfg['fusion']['gamma0'],legacy=cfg['fusion']['axis_Tgrid'])
            for m in OURS:
                rec=data[m][r]; assert rec['oof'].shape==(540,27) and rec['held'].shape==(270,27) and all(np.isfinite(rec[k]).all() for k in ('oof','held')) and (rec['members'] is None or np.isfinite(rec['members']).all())
    refs={'v1':v['scores']['ours_frozen'],'freqtime_mix':a['scores']['ours_freqtime_mix'],**{m:b['scores']['ours_'+m] for m in OURS[2:]}}
    return data,refs


def predict(z,bank,gamma,config):
    base,d,c,b=bank; root=[]
    for i,p in enumerate(config['axis']):
        q,w=prob(z,p['T']); root.append((base+p['gamma']*w[:,None]*np.einsum('na,ad->nd',q,d))[:,i])
    return assemble(np.column_stack(root),relative(z,c,b,gamma)*1000.)


def compute(y):
    ins,refs=inputs(); contexts={}; ratios={}
    for r in ROOMS:
        f,s,h=fold(r); info=variance_ratio(y[s,:,0].mean(1),ROOM[s],PERSON[s],ACTION[s]); ratios[r]=info
        lock=np.asarray(info['ratio'])<2.; info['locked']=lock.tolist(); info['expected_x_only']=lock.tolist()==[True,False,False]
        contexts[r]=(prototypes(y,f,s),inner_groups(y,s,h),lock)
    config={m:{r:select(ins[m][r]['oof'],contexts[r][1],contexts[r][2]) for r in ROOMS} for m in OURS}
    for m in OURS:
        for r in ROOMS:
            p=config[m][r][VARIANTS[0]]['axis']; q=ins[m][r]['legacy']
            assert [(v['T'],v['gamma']) for v in p]==[(v['T'],v['gamma0']) for v in q],(m,r,p,q)
    return ins,refs,contexts,ratios,config


def predictions(ins,ctx,cfg,m,v,seed_index=None):
    return np.concatenate([predict(ins[m][r]['held'] if seed_index is None else ins[m][r]['members'][seed_index],ctx[r][0],ins[m][r]['gamma'],cfg[m][r][v]) for r in ROOMS])


def run():
    gt0=gt(); const=sentinel(gt0); ins,ref,ctx,ratios,cfg=compute(gt0); perm,h=permutation()
    scores={'const':const,'old_v1':ref['v1']}; report={}; pairs=[]; rows=[]
    for m in OURS:
        report[m]={}
        for v in VARIANTS:
            k=f'{m}/{v}'; p=predictions(ins,ctx,cfg,m,v); s=summarize(p,gt0,KEYS)[0]; scores[k]=s
            if v==VARIANTS[0]:
                for r in ('overall',*ROOMS): check(s[r],ref[m][r],k+'/'+r)
            pk=k+'/perm'; scores[pk]=summarize(np.concatenate([a[perm] for a in np.split(p,3)]),gt0,KEYS)[0]
            pairs.extend([(k,'const',ENDPOINTS),(k,pk,ENDPOINTS)])
            primary=tests(scores,[(k,'old_v1',ENDPOINTS)])
            verdict=dict(root_le_180_4=bool(s['overall']['root_err_mm']<=180.4),overall_all_le_v1=all(s['overall'][x]<=ref['v1']['overall'][x]+1e-9 for x in ENDPOINTS),
                         rooms_not_worse=[r for r in ROOMS if all(s[r][x]<=ref['v1'][r][x]+1e-9 for x in ENDPOINTS)])
            report[m][v]=dict(scores=s,calibration={r:cfg[m][r][v] for r in ROOMS},primary_vs_v1=primary,verdict=verdict,permutation_scores=scores[pk]['overall'])
    joint=tests(scores,pairs)
    for m,vals in report.items():
        for v,item in vals.items():
            item['const_and_perm_tests']=[t for t in joint if t['left']==f'{m}/{v}']
            for r in ('overall',*ROOMS):
                s=item['scores'][r]; row=dict(model=m,variant=v,split=r,**{k:s[k] for k in ENDPOINTS},**dict(zip(('rmse_x','rmse_y','rmse_z'),s['root_rmse_xyz_mm'])))
                if r in ROOMS:
                    for axis,q in zip('xyz',item['calibration'][r]['axis']): row.update({f'T_{axis}':q['T'],f'gamma_{axis}':q['gamma']})
                else:
                    for t in item['primary_vs_v1']+item['const_and_perm_tests']:
                        tag='perm' if t['right'].endswith('/perm') else t['right']
                        for stat in ('p','p_holm','wins','mean_delta_mm'): row[f'{tag}_{t["metric"]}_{stat}']=t[stat]
                rows.append(row)
    csv_out('phys_root_router_summary.csv',rows)
    out=dict(physical=ratios,rule_a_expected_pass=all(v['expected_x_only'] for v in ratios.values()),perm_hash=h,models=report,
             selection='Source-only clip-mean L2 (V2/V3); V4 per-axis MAE; tolerance band 0.05 mm from true minimum. Reuse T_rel=1 because fused logits already temperature-calibrated.',
             paired_holm='vs v1 per-row four endpoints; vs constant and permutation jointly across all rows',
             room_criterion='All four endpoints no worse within each room; 1e-9 numerical tolerance.')
    dump('phys_root_router_results.json',out); print('Root audit complete; Rule A X-only assertion:',out['rule_a_expected_pass'],flush=True)

if __name__=='__main__': run()
