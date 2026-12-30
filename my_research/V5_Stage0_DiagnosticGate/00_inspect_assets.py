"""Read-only inventory of scoped cache, P2 archives and DetLimit outputs."""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
G = ROOT.parent
B = G / 'V5_Stage2B_TopoDynDecoder'
CACHE = B / 'cache_s2b_rawmat'
P2 = G / 'UnsupervisedGTProtoAblation'
FIX = G / 'V5_Stage2B_Fix_DetLimit' / 'full'
ROOMS = ('E01', 'E02', 'E03')
KEYS = [(r, f'S{s:02}', f'A{a:02}') for i,r in enumerate(ROOMS) for s in range(i*10+1,i*10+11) for a in range(1,28)]
TARGET = np.linspace(10,285,50,dtype=int)

def scan_cache():
    manifest=json.loads((CACHE/'manifest.json').read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256(b''.join((B/'scripts'/p).read_bytes() for p in ('features.py','core.py','frozen_math.py'))).hexdigest()
    assert manifest['schema']==1 and manifest['stage']=='Stage2B' and Path(manifest['owner'])==CACHE
    assert manifest['source_hash']==fingerprint and manifest['targets']==TARGET.tolist() and manifest['lags']==[-4,0]
    files={p.name for p in CACHE.glob('*.npz')}
    assert files=={'_'.join(k)+'.npz' for k in KEYS}
    packs={name:[] for name in manifest['shape']}
    for key in KEYS:
        p=CACHE/('_'.join(key)+'.npz')
        assert p.resolve()==p
        with np.load(p,allow_pickle=False) as arrays:
            assert set(arrays.files)==set(packs),p
            for name in packs:
                a=arrays[name]
                assert list(a.shape)==manifest['shape'][name] and a.dtype==np.float32 and np.isfinite(a).all(),(p,name)
                packs[name].append(a)
    data={k:np.stack(v) for k,v in packs.items()}
    assert not data['gt_rel_50'][:,:,0].any()
    return manifest,data

def main():
    manifest,data=scan_cache()
    backbone=G/'FreqTimeSpecNet'/'models.py'
    spec=importlib.util.spec_from_file_location('stage0_p2_asset',backbone)
    model_file=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_file)
    model=model_file.make_model('freqtime_mix',.2)
    modules={type(m).__name__ for m in model.modules()}
    assert not any('BatchNorm' in m or 'InstanceNorm' in m for m in modules)
    predictions={}
    for i,r in enumerate(ROOMS):
        path=P2/'predictions'/f'unsup_geo_proto_{r}.npz'
        if not path.is_file():
            continue
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['held_rows'],np.arange(270*i,270*(i+1))) and np.array_equal(z['target_frames'],TARGET)
            predictions[r]=dict(path=str(path), fields={k:list(z[k].shape) for k in z.files}, calibration=json.loads(str(z['calibration'])))
    joint_source=G/'V5_Stage1_KinematicAndSSMProbe'/'gt_kinematics.py'
    assignments={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(joint_source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('JOINTS','PARENTS','LEFT','RIGHT')}
    gt=data['gt_rel_50']; lengths=np.linalg.norm(gt[:,:,1:]-gt[:,:,assignments['PARENTS']],axis=-1)
    side_lengths=[[float(np.median(lengths[:,:,k-1])) for k in assignments[side]] for side in ('LEFT','RIGHT')]
    expected_files=sorted(p.name for p in FIX.iterdir() if p.is_file() and not p.suffix.lower() in ('.mat',))
    obj=dict(cache=dict(path=str(CACHE),manifest='PASS',count=len(KEYS),dtype=manifest['dtype'],keys=manifest['shape'],
                        clip_mapping=[dict(clip_index=i,env=r,subject=s,action=a,clip_id='_'.join((r,s,a))) for i,(r,s,a) in enumerate(KEYS)]),
             p2=dict(delivery=str(P2/'DELIVERY_P2.md'),sources=[str(P2/p) for p in ('p2_model.py','p2_io.py','gt_manifold_cluster.py','train_unsup_proto.py')],
                     backbone=str(backbone),parameters=sum(p.numel() for p in model.parameters()),module_types=sorted(modules),
                     architecture=str(model),historical_feature_paths={str(p):p.is_file() for p in (G/'SpecCNNProtoProbe'/'spec2d_E01_E03.npz',G/'TimeFreqProtoProbe'/'tf_features_E01_E03.npz')},
                     input='5 x 24 native frequency/time map + separate handcrafted TF branch. Stage 2B contains 50 x 18 pooled bands per width.',
                     prototypes='27 clusters, KMeans++ n_init=20 seed=42, source relative time means, Frobenius normalization + proper rotation, native geometric median write-back',
                     routing='Source-only OOF temperature/fusion/gamma selection, entropy confidence and geometric prototype mixture, 3-member mean logits',predictions=predictions),
             fix=dict(path=str(FIX),files=expected_files,prediction_candidates=[n for n in expected_files if Path(n).suffix in ('.npz','.npy','.pt','.h5','.pkl','.parquet')],
                      per_action=str(FIX/'loro_per_action.csv')),joint_mapping=assignments|dict(source=str(joint_source),median_limb_edge_mm=side_lengths),
             d1_asset_gaps=['Stage 2B manifest has no lag=0 amplitude bands','P2 native 5x24 maps and TF branches are not fields in the Stage 2B pack','P2 training uses source absolute root-YZ supervision absent from the root-relative packs'])
    (ROOT/'reports'/'asset_manifest.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('cache',len(KEYS),'P2 params',obj['p2']['parameters'],'pred folds',list(predictions),'fix prediction candidates',obj['fix']['prediction_candidates'])
    print('archived prediction shapes', {r:d['fields']['pred_routed'] for r,d in predictions.items()})
    print('P2 calibration', {r:{k:v for k,v in d['calibration'].items() if k in ('cnn','tf','fusion')} for r,d in predictions.items()})
    print('L/R edge medians',side_lengths)

if __name__=='__main__':
    main()
