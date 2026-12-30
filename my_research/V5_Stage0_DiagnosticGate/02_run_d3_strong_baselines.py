"""D3 unconditional pose codebooks and initial-frame oracle, cache only."""
import time
from common import *
from sklearn.cluster import KMeans

K_VALUES=(1,2,4,10,20)
FAMILIES=('Rel','PA','rPA','EnergyScore')


def split(protocol):
    rooms=ROOMS if protocol in ('LORO','LORO_x_LOAO') else (None,)
    acts=ACTIONS if protocol in ('LOAO','LORO_x_LOAO') else (None,)
    for room in rooms:
        for action in acts:
            held_room=(ROOM==room) if room else np.ones(len(KEYS),bool)
            held_act=(ACTION==action) if action else np.ones(len(KEYS),bool)
            train=(~held_room if room else held_room)&(~held_act if action else held_act)
            yield np.flatnonzero(train),np.flatnonzero(held_room&held_act)


def codebook(train_centers,k):
    if k==1:
        return geomed(train_centers)[None]
    labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(train_centers.reshape(len(train_centers),51))
    if len(np.unique(labels))!=k:
        raise ValueError('Empty K-means cluster')
    return np.stack([geomed(train_centers[labels==i]) for i in range(k)])


def mirror_pose(pose):
    return chiral(pose[None])[0]


def mirror_books(train,base,two):
    direct=np.stack([base,mirror_pose(base)])
    start=int(np.argmax(np.linalg.norm((two-base).reshape(2,-1),axis=-1)))
    center=two[start]
    # Alternate paired assignments and a native jointwise median of folded training poses.
    for _ in range(20):
        other=mirror_pose(center)
        d1=np.square(train-center).sum((1,2)); d2=np.square(train-other).sum((1,2))
        flipped=d2<d1
        folded=train.copy()
        if np.any(flipped):
            folded[flipped]=chiral(train[flipped,None],reference=np.broadcast_to(center,(flipped.sum(),1,17,3)))[:,0]
        update=geomed(folded)
        if np.max(np.abs(update-center))<1e-5:
            center=update
            break
        center=update
    return direct,np.stack([center,mirror_pose(center)])


def evaluate(bank,gt):
    """Clip-level best candidate, plus proper score on flattened trajectories."""
    pose=bank[None,:,None,:,:]
    y=gt[:,None]
    rel=np.linalg.norm(pose-y,axis=-1).mean((2,3))
    a=bank-bank.mean(-2,keepdims=True)
    b=gt-gt.mean(-2,keepdims=True)
    cov=a[None,:,None].swapaxes(-1,-2)@b[:,None]
    u,s,vt=np.linalg.svd(cov)
    sign=np.where(np.linalg.det(u@vt)<0,-1.,1.)
    u[...,:,-1]*=sign[...,None]
    z=a[None,:,None]@(u@vt)
    var=np.square(a).sum((1,2))[None,:,None]
    factor=np.divide(s[...,:2].sum(-1)+s[...,2]*sign,var,out=np.zeros_like(sign),where=var>1e-20)
    pa=np.linalg.norm(z*factor[...,None,None]-b[:,None],axis=-1).mean((2,3))
    rigid=np.linalg.norm(z-b[:,None],axis=-1).mean((2,3))
    delta=np.square(pose-y).sum((2,3,4))
    spread=np.linalg.norm((bank[:,None]-bank[None]).reshape(len(bank),len(bank),-1),axis=-1).mean()*np.sqrt(50)
    energy=np.sqrt(delta).mean(1)-.5*spread
    return np.stack([a.min(1) for a in (rel,pa,rigid)]+[energy],axis=-1)


def run(data):
    start=time.perf_counter()
    gt=data['gt_rel_50'].astype(float); clip=centers(gt)
    groups={}; tests=[]
    for protocol in ('LORO','LOAO','LORO_x_LOAO'):
        labels=tuple(str(k) for k in K_VALUES)+('2_chiral_gmed','2_chiral_cluster')
        scores={k:np.full((len(gt),4),np.nan) for k in labels}
        counts=np.zeros(len(gt),int)
        for tr,te in split(protocol):
            assert not np.intersect1d(tr,te).size
            train=clip[tr]
            banks={str(k):codebook(train,k) for k in K_VALUES}
            banks['2_chiral_gmed'],banks['2_chiral_cluster']=mirror_books(train,banks['1'][0],banks['2'])
            counts[te]+=1
            for k,bank in banks.items():
                for ids in np.array_split(te,(len(te)+31)//32):
                    scores[k][ids]=evaluate(bank,gt[ids])
        assert np.all(counts==1) and all(np.isfinite(v).all() for v in scores.values())
        groups[protocol]={g:{k:dict(zip(FAMILIES,subject_mean(v,acts))) for k,v in scores.items()} for g,acts in GROUPS.items()}
        family=[]
        for k in labels[1:]:
            for col,m in enumerate(FAMILIES):
                delta=subject_values(scores['1'][:,col]-scores[k][:,col])
                family.append(dict(protocol=protocol,metric=m,variant=k,**paired(delta)))
        tests.extend(holm(family))
        print(f'D3 {protocol}: all 810 held-out clips scored',flush=True)
    rng=np.random.default_rng(42)
    t0={}
    normal=gt[:,0:1]
    matched=np.empty((len(gt),5))
    for tr,te in split('LORO'):
        anchor=geomed(gt[tr].reshape(-1,17,3))
        matched[te]=errors(anchor,gt[te],components=True)
    for key,pred in [('P0',normal),('P0_noise20',normal+rng.normal(0,20,normal.shape)),
                     ('P0_noise40',normal+rng.normal(0,40,normal.shape)),('Clip-Static',clip[:,None])]:
        pred=pred.copy(); pred[:,:,0]=0
        t0[key]=errors(pred,gt,components=True)
    t0['const_sentinel']=matched
    names=('Rel','PA','rPA','static_err','dyn_res_err')
    anchors={g:{k:dict(zip(names,subject_mean(v,acts))) for k,v in t0.items()} for g,acts in (GROUPS|{a:(a,) for a in ACTIONS}).items()}
    anchor_tests=[]
    for key in ('P0','P0_noise20','P0_noise40','Clip-Static'):
        for col,name in enumerate(names):
            d=subject_values(matched[:,col]-t0[key][:,col])
            anchor_tests.append(dict(metric=name,variant=key,**paired(d)))
    tests.extend(holm(anchor_tests))
    report=dict(n_subjects=30,n_clips=810,codebooks=groups,anchors=anchors,paired_all_27=tests,
                energy_definition='Euclidean norm of the complete flattened 50x17x3 trajectory in mm, equal weights',
                fitting='Native clip geometric medians from the current training fold, KMeans++ n_init=10 seed=42, then jointwise geometric median write-back.',
                scoring='Minimum over the same K whole-segment hypotheses separately by metric. P0 is the GT at TARGET[0]=10, noise preserves pelvis=0.',wall_s=time.perf_counter()-start)
    write('d3_baselines_report.json',report)
    md=['# D3 无条件码本与初始帧基线','','810 段，30 人。以下为 all_27 受试者等权汇总。','',
        '| 划分 | K | min-Rel | min-PA | min-rPA | Energy Score |','|---|---|---:|---:|---:|---:|']
    for protocol,book in groups.items():
        for k,r in book['all_27'].items():
            md.append(f'| {protocol} | {k} | '+' | '.join(f'{x:.3f}' for x in r.values())+' |')
    md.extend(['','| 初始帧或参照 | Rel | PA | rPA | 静态误差 | 动态残差误差 |','|---|---:|---:|---:|---:|---:|'])
    for key,r in anchors['all_27'].items():
        md.append(f'| {key} | '+' | '.join(f'{x:.3f}' for x in r.values())+' |')
    md.extend(['','误差单位为 mm。Energy Score 使用完整展平轨迹的欧氏范数。','历史参考为常量 115.320 mm 与 Clip-Static 58.821 mm。表中为当前同口径实算。'])
    write('d3_summary.md','\n'.join(md)+'\n')
    return report

if __name__=='__main__':
    guarded_runs()
    run(assets.scan_cache()[1])
