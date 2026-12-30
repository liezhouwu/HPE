"""D2 joint motion, cached WiFi associations, and anatomical mirror checks."""
import time
from common import *
from scipy.stats import rankdata

REGIONS={'Torso':[0,7,8,9,10],'L-Arm':[11,12,13],'R-Arm':[14,15,16],'L-Leg':[4,5,6],'R-Leg':[1,2,3]}
PAIRS=[(4,5),(7,8),(9,10),(13,14),(15,16),(17,18),(20,21),(22,23),(24,25)]


def corr(a,b,rank=False):
    if rank:
        a,b=rankdata(a,axis=0),rankdata(b,axis=0)
    a,b=a-a.mean(0),b-b.mean(0)
    den=np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)
    return np.divide((a*b).sum(0),den,out=np.zeros_like(den),where=den>1e-12)


def mirror_validation(gt):
    # Bone identities are exchanged by the label swap, so compare corresponding edges.
    bone=lambda x:np.linalg.norm(x[...,1:,:]-x[...,list(PARENTS),:],axis=-1)
    mirrored=chiral(gt)
    inv=float(np.max(np.abs(chiral(mirrored)-gt)))
    bone_err=float(np.max(np.abs(bone(mirrored)-bone(gt)[...,SWAP[1:]-1])))
    assert max(inv,bone_err)<1e-5
    rows=[]
    for l,r in PAIRS:
        a,b=gt[l-1::27],gt[r-1::27]
        d=np.linalg.norm(a-b,axis=-1).mean((1,2)); m=np.linalg.norm(chiral(a)-b,axis=-1).mean((1,2))
        row=dict(pair=f'A{l:02}/A{r:02}',before_mm=float(d.mean()),after_mm=float(m.mean()),**paired(d-m))
        rows.append(row)
    holm(rows)
    for row in rows:
        row['pass']=row['delta']>0 and row['holm_p']<.05
    return dict(involution_mm=inv,bone_max_abs_mm=bone_err,pairs=rows,all_pass=all(r['pass'] for r in rows))


def run(data):
    start=time.perf_counter()
    gt=data['gt_rel_50'].astype(float)
    joint=json.loads((REPORT/'asset_manifest.json').read_text(encoding='utf-8'))['joint_mapping']['JOINTS']
    var=np.square(gt-gt.mean(1,keepdims=True)).sum(-1).mean(1)
    static_dyn=np.linalg.norm(gt-centers(gt)[:,None],axis=-1).mean(1)
    # Static-only residual denominator obtained from the GT geometric-median trajectory.
    rows={}
    for name,subset in (GROUPS|{a:(a,) for a in ACTIONS}).items():
        v=np.array(subject_mean(var,subset)); d=np.array(subject_mean(static_dyn,subset)); q=np.array(subject_mean(np.sqrt(var),subset))
        def describe(idx):
            ids=np.atleast_1d(idx); motion=np.sqrt(var[:,ids].mean(1)); residual=static_dyn[:,ids].mean(1)
            num,den=subject_mean(motion,subset),subject_mean(residual,subset)
            return dict(gt_dyn_rms_mm=num,variance_share_pct=float(v[ids].sum()/v.sum()*100),
                        static_only_dyn_res_err_mm=den,rms_over_static_only_dyn_res_err=num/den if den else None)
        rows[name]=dict(joints={j:describe(i) for i,j in enumerate(joint)},regions={r:describe(idx) for r,idx in REGIONS.items()})
    i,j=np.triu_indices(50,k=10)
    init=centers(np.repeat(gt[:,:3],repeats=[17,17,16],axis=1)) if False else geomed(gt[:,:3].transpose(1,0,2,3))
    displacement=np.linalg.norm(gt-init[:,None],axis=-1).mean(-1)
    curves=[]
    valid=[]
    for n,p in enumerate(gt):
        active=displacement[n,5:45]>=np.median(displacement[n,5:45]); mask=np.pad(active,(5,5))
        keep=mask[i]&mask[j]; ii,jj=i[keep],j[keep]
        if not len(ii):
            raise RuntimeError(f'No eligible active pairs for {KEYS[n]}')
        distance=-np.linalg.norm(p[ii]-p[jj],axis=-1)
        vel=np.linalg.norm(np.gradient(p,TARGET/10.,axis=0),axis=-1)
        traces=[np.expm1(data[k][n].astype(float)).mean(1) for k in ('spec_32_conj_m4','spec_128_conj_m4','spec_32_amp_m4','spec_128_amp_m4')]
        controls=[data[k][n,ii,jj,None] for k in ('S_dyn_cir_m4','S_amp_db_m4')]
        curves.append(np.stack([corr(distance,s,rank) for s in controls for rank in (True,False)]+
                               [corr(vel,np.asarray(s)[:,None],rank) for s in (data['gt_v_50'][n],*traces) for rank in (True,False)],axis=-1))
        valid.append(int(keep.sum()))
    curve=np.asarray(curves)
    cols=[f'{s}_{m}' for s in ('dyn_cir','amp_ssm','gt_speed','conj_32_power','conj_128_power','amp_32_power','amp_128_power') for m in ('spearman','pearson')]
    obs={}
    for tag,mask in [('overall',np.ones(len(KEYS),bool)),*((r,ROOM==r) for r in ROOMS)]:
        ix=np.flatnonzero(mask)
        obs[tag]={g:{joint[k]:dict(zip(cols,val)) for k,val in enumerate(subject_mean(curve[ix],acts,ix))} for g,acts in GROUPS.items()}
    top=sorted(obs['overall']['all_27'].items(),key=lambda x:x[1]['dyn_cir_spearman'],reverse=True)[:5]
    mv=mirror_validation(gt)
    import csv
    with (assets.FIX/'loro_per_action.csv').open(encoding='utf-8',newline='') as f:
        weak={arm:[r['action'] for r in csv.DictReader(f) if False] for arm in ()}
        fix=list(csv.DictReader(f))
    weak={arm:[r['action'] for r in fix if r['arm']==arm and r['condition']=='normal' and r['seed']=='mean' and float(r['dyn_cos'])<.05] for arm in ('coupled_notopo','coupled_proto_convex')}
    report=dict(n_subjects=30,n_clips=810,motion=rows,observability=obs,top5_dyn_cir_spearman=top,
                active_pair_counts=dict(min=min(valid),median=float(np.median(valid)),max=max(valid)),mirror_validation=mv,
                fix_weak_actions=weak,fix_mirror=dict(status='UNAVAILABLE',reason='DetLimit archived scalar metrics only',gate_plus_0_15=None),
                notes=['GT speeds use nonuniform TARGET times; cached gt_v_50 is pooled log-RMS reference.',
                       'Energy traces are proxies from expm1 of pooled log powers.',
                       'Joint/region dyn_res_err denominator is the clip-static GT geometric median baseline.'],wall_s=time.perf_counter()-start)
    write('d2_joint_chiral_report.json',report)
    md=['# D2 关节可观测性与手性核查','', '810 段，30 人受试者等权汇聚。', '', '| 区域 | all_27 方差占比 | large_18 | static_root_9 |','|---|---:|---:|---:|']
    for name in REGIONS:
        md.append('| '+name+' | '+' | '.join(f"{rows[g]['regions'][name]['variance_share_pct']:.2f}%" for g in ('all_27','large_18','static_root_9'))+' |')
    md.extend(['','S_dyn_cir 活跃帧 Spearman 前五。'+ '、'.join(f"{name} {r['dyn_cir_spearman']:.4f}" for name,r in top),'',
               '| 配对 | 原始距离 mm | 镜像距离 mm | Holm p |','|---|---:|---:|---:|'])
    for r in mv['pairs']:
        md.append(f"| {r['pair']} | {r['before_mm']:.3f} | {r['after_mm']:.3f} | {r['holm_p']:.6f} |")
    md.extend(['',f"真实动作配对通过 {sum(r['pass'] for r in mv['pairs'])}/9。DetLimit 未归档逐帧预测，+0.15 门槛无可用结果。"])
    write('d2_summary.md','\n'.join(md)+'\n')
    return report

if __name__=='__main__':
    guarded_runs()
    run(assets.scan_cache()[1])
