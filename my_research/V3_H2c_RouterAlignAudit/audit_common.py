"""Reconstruct the frozen V3 router and evaluate E01–E03 only."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax, xlogy

sys.dont_write_bytecode = True
BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT/'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI/'V3_H2c_RouterAlignAudit'
TF_FEATURES = GEMINI/'TimeFreqProtoProbe/tf_features_E01_E03.npz'
CEILING = GEMINI/'V3_CeilingAndDynAudit/summary.json'
ROOMS = ('E01','E02','E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1,28))
KEYS = np.array([(room,f'S{s:02d}',a) for i,room in enumerate(ROOMS)
                 for s in range(i*10+1,i*10+11) for a in ACTIONS])
ROOM, PERSON, ACTION = KEYS.T
LABEL = np.tile(np.arange(27),30)
FRAMES = np.linspace(10,285,50,dtype=int)
BRANCHES = ('SpecCNN','TF105','Fused')
METRICS = ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')


def module(path):
    spec = importlib.util.spec_from_file_location('h2c_'+path.stem,path)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


def json_read(path):
    if path.resolve(strict=True) != path:
        raise ValueError(f'Redirected input {path}')
    return json.loads(path.read_text(encoding='utf8'))


def write(path, operation):
    if path.parent != OUT or path.resolve() != path:
        raise ValueError(f'Unexpected output {path}')
    temporary = path.with_suffix(path.suffix+'.tmp')
    if temporary.resolve() != temporary:
        raise ValueError(f'Redirected temporary path {temporary}')
    with temporary.open('wb') as stream:
        operation(stream)
    temporary.replace(path)


def save_json(name, content):
    payload = json.dumps(content,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    write(OUT/name, lambda f: f.write(payload.encode('utf8')))


def load_tf(history):
    if not TF_FEATURES.is_file():
        return None
    with np.load(history.safe(TF_FEATURES),allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['keys'],KEYS)
        np.testing.assert_array_equal(cache['done'],np.ones(810,dtype=bool))
        np.testing.assert_array_equal(cache['dims'],(54,25,26,105))
        if Path(cache['raw_root'].item()) != DATA_ROOT or cache['version'].item() != 'timefreq-v1':
            raise ValueError('Invalid TF105 provenance')
        x = cache['features']
        history.check_array(x,(810,105),TF_FEATURES)
    return x


def relative_bank(gt, fit, median):
    rel = (gt[fit,:,1:]-gt[fit,:,:1])/1000.
    return median(rel.reshape(-1,16,3)), np.stack([median(rel[ACTION[fit]==a].reshape(-1,16,3)) for a in ACTIONS])


def route(z, branch, fold):
    const_root, root_bank, const_rel, rel_bank = fold['bank']
    probability = softmax(z,axis=1)
    const = fold['cfg']
    gamma = const['fusion' if branch == 'Fused' else {'SpecCNN':'cnn','TF105':'tf'}[branch]]['gamma0']
    def confidence(p):
        return np.clip(1+xlogy(p,p).sum(1)/np.log(27),0,1)
    w = (gamma*confidence(probability))[:,None,None]
    rel = 1000*((1-w)*const_rel+w*(probability @ rel_bank.reshape(27,48)).reshape(-1,16,3))
    root = np.broadcast_to(const_root,(len(z),3)).copy()
    for axis,p in enumerate(fold['axis']):
        q = softmax(z/p['T'],axis=1)
        root[:,axis] += p['gamma']*confidence(q)*(q @ root_bank[:,axis])
    pose = root[:,None]+np.concatenate((np.zeros((len(z),1,3)),rel),axis=1)
    return np.broadcast_to(pose[:,None],(len(z),50,17,3)),probability


def branch_logits(cnn, tf, alpha):
    return dict(SpecCNN=cnn,TF105=tf,Fused=alpha*cnn+(1-alpha)*tf)


def load():
    history = module(GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py')
    helper = module(GEMINI/'V3_H2b_DynResidual/h2b_common.py')
    metric = history.history_eval()
    gt, frozen, v3, inputs = history.reconstruction()
    _, validation = history.check_zero(metric,gt,frozen,v3)
    np.testing.assert_array_equal(history.KEYS,KEYS)
    np.testing.assert_array_equal(history.FRAMES,FRAMES)
    step = history.read_json(history.STEP20)['primary'][history.ARM]['folds']
    folds = {}
    with np.load(history.safe(history.TF),allow_pickle=False) as tf:
        meta = json.loads(tf['meta'].item())
        for room in ROOMS:
            source, held = np.flatnonzero(ROOM!=room), np.flatnonzero(ROOM==room)
            fit_mask = ((source//27)%10)<8
            fit = source[fit_mask]
            for name, idx in (('source',source),('held',held),('fit',fit)):
                np.testing.assert_array_equal(meta[room][name],idx)
            if set(PERSON[source]) & set(PERSON[held]):
                raise ValueError('Overlapping subjects')
            cfg = step[room]['calibration']
            path = history.GEO/'predictions'/f'{history.ARM}_{room}.npz'
            with np.load(history.safe(path),allow_pickle=False) as cnn:
                np.testing.assert_array_equal(cnn['source_keys'],KEYS[source])
                np.testing.assert_array_equal(cnn['held_keys'],KEYS[held])
                np.testing.assert_array_equal(cnn['seeds'],[42,43,44])
                held_cnn = (cnn['held_cnn_members']/cfg['cnn']['T']).mean(0)
                inner_cnn = cnn['oof_cnn']/cfg['cnn']['T']
            tf_t = meta[room]['params']['tf105']['T']
            held_tf = tf[f'held_tf_{room}'][held]*tf_t/cfg['tf']['T']
            inner_tf = tf[f'oof_tf_{room}'][source]*tf_t/cfg['tf']['T']
            alpha = cfg['fusion']['alpha']
            root = history.root_prototypes(gt[source],fit_mask,PERSON[source],ACTION[source])
            rel = relative_bank(gt,fit,helper.legacy_rel_median)
            fold = dict(source=source,held=held,target=branch_logits(held_cnn,held_tf,alpha),
                        inner=branch_logits(inner_cnn,inner_tf,alpha),bank=(*root,*rel),
                        cfg=cfg,axis=v3['calibration'][room]['axis'])
            prior, _ = route(fold['target']['Fused'],'Fused',fold)
            np.testing.assert_allclose(prior,frozen['ours_v2'][held],rtol=0,atol=1e-4)
            folds[room] = fold
    baseline_z = np.concatenate([fold['target']['Fused'] for fold in folds.values()])
    classification = classify(softmax(baseline_z,axis=1),LABEL)
    np.testing.assert_allclose([classification['top1'],classification['entropy_norm']],
                               [0.27901234567901234,0.6140055694039773],rtol=0,atol=1e-9)
    oracle = json_read(CEILING)['part1']['scores']['action_static_median']['overall']
    return dict(gt=gt,frozen=frozen,metric=metric,folds=folds,validation=validation,
                oracle=oracle,tf=load_tf(history),inputs=[*inputs,str(CEILING)])


def classify(p, labels):
    order = np.argsort(-p,axis=1,kind='stable')
    return dict(top1=float((order[:,0]==labels).mean()),
                top3=float((order[:,:3]==labels[:,None]).any(1).mean()),
                entropy_norm=float(-xlogy(p,p).sum(1).mean()/np.log(27)))


def collect(packets, data, subjects=True):
    indices = np.concatenate([v[0] for v in packets])
    poses = np.concatenate([v[1] for v in packets])
    probability = np.concatenate([v[2] for v in packets]) if packets[0][2] is not None else None
    metric = data['metric'].metric_arrays(poses,data['gt'][indices])
    def group(mask):
        row = {k:float(metric[k][mask].mean()) for k in METRICS}
        row['root_rmse_xyz_mm'] = np.sqrt(metric['root_mse_xyz_mm2'][mask].mean(0)).tolist()
        if probability is not None:
            row.update(classify(probability[mask],LABEL[indices[mask]]))
        return row
    out = {room:group(ROOM[indices]==room) for room in ROOMS}
    out['overall'] = group(np.ones(len(indices),bool))
    if subjects:
        out['by_subject'] = {s:group(PERSON[indices]==s) for s in np.unique(PERSON[indices])}
    return out


def dividends(row, baseline, oracle):
    names = (*METRICS,'Root RMSE Y','Root RMSE Z')
    def unpack(x):
        return [x[k] for k in METRICS]+x['root_rmse_xyz_mm'][1:]
    return {k:100*(a-b)/(a-c) if a>c else None for k,a,b,c in zip(names,unpack(baseline),unpack(row),unpack(oracle))}
