"""Prediction-only audit of network motion and staticization."""
from metrics_and_stats import *


def dynamic(pred,gt):
    def features(p):
        r=p-p[:,:,:1]; return (r-r.mean(1,keepdims=True)).reshape(len(p),-1)
    p,y=features(pred),features(gt)
    pv,yv=p.var(1),y.var(1); pn,yn=np.linalg.norm(p,axis=1),np.linalg.norm(y,axis=1)
    cos=np.divide((p*y).sum(1),pn*yn,out=np.zeros(len(p)),where=(pn*yn)>0)
    return dict(cosine=cos,variance_ratio=pv/(yv+1e-12),rms_ratio=np.sqrt(np.mean(p*p,1))/np.maximum(np.sqrt(np.mean(y*y,1)),1e-12),zero_norm=(pn*yn)==0)


def staticize(p,hybrid=False):
    root=p[:,:,:1]; rel=p-root
    return (root if hybrid else root.mean(1,keepdims=True))+np.broadcast_to(rel.mean(1,keepdims=True),p.shape)


def stats(x):
    return dict(mean=float(np.mean(x)),median=float(np.median(x)),std=float(np.std(x)))


def run():
    y=gt(); c=sentinel(y); ledger=read_json(LEDGER)['scores']; check(c['overall'],ledger['const_root_const_rel']['overall'],'constant ledger')
    models={}; scores={}; pairs=[]; rows=[]
    for m,p in baselines():
        d=dynamic(p,y); res={}; base=summarize(p,y,KEYS)[0]; scores[m]=base
        check(base['overall'],ledger[m]['overall'],m)
        for r in ROOMS: check(base[r],ledger[m][r],f'{m}/{r}')
        for name in ('static','hybrid'):
            key=f'{m}_{name}'; scores[key]=summarize(staticize(p,name=='hybrid'),y,KEYS)[0]
            res[name]=scores[key]['overall']; pairs.append((key,m,ENDPOINTS))
        d_summary={k:{'clips':stats(v),'subjects':stats([v[PERSON==s].mean() for s in sorted(set(PERSON))])} for k,v in d.items() if k!='zero_norm'}
        diffs={k:float(np.std([base['by_subject'][s][k]-c['by_subject'][s][k] for s in sorted(set(PERSON))])) for k in ENDPOINTS[:2]}
        models[m]=dict(dynamic=d_summary,dynamic_zero_norm_clips=int(d['zero_norm'].sum()),original=base['overall'],diff_std=diffs,**res)
    paired=tests(scores,pairs)
    for m,v in models.items():
        v['paired_tests']=[t for t in paired if t['right']==m]
        for name in ('original','static','hybrid'):
            sc=v[name]; rows.append(dict(model=m,variant=name,**{k:sc[k] for k in ENDPOINTS},
                **dict(zip(('rmse_x','rmse_y','rmse_z'),sc['root_rmse_xyz_mm'])),**{k:x['clips']['mean'] for k,x in v['dynamic'].items()},
                diff_std_abs=v['diff_std'][ENDPOINTS[0]],diff_std_root=v['diff_std'][ENDPOINTS[1]],
                **{f'{t["metric"]}_{k}':t[k] for t in v['paired_tests'] if t['left']==f'{m}_{name}' for k in ('mean_delta_mm','wins','p','p_holm')}))
    csv_out('sota_dynamic_audit.csv',rows); dump('sota_dynamic_audit.json',dict(constant=c['overall'],models=models,paired_tests=paired,
      ledger=str(LEDGER),holm_family='5 baselines × 2 staticizations × 4 endpoints',zero_cosine='zero norm maps to 0; counted separately'))
    print('Five baseline ledgers and constant sentinel reproduced.',flush=True)

if __name__=='__main__': run()
