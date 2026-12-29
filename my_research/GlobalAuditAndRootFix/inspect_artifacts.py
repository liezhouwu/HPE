"""Inspect only named E01–E03 artifacts; never enumerate dataset directories."""
from common import *


def main():
    data={'rooms':ROOMS,'key_index_order':KEYS.tolist(),'target_frames':FRAMES.tolist(),'archives':{},'logs':{},'ground_truth':{},'source_helpers':{}}
    def inspect(p,key_pairs):
        with archive(p) as z:
            for k,keys in key_pairs: check_keys(z[k],keys)
            data['archives'][str(p.relative_to(G))]={k:{'shape':z[k].shape,'dtype':str(z[k].dtype)} for k in z.files}
    for r in ROOMS:
        f,s,h=fold(r)
        for m in MODELS:
            inspect(baseline_path(m,r),[('keys',KEYS[h])]); p=BL/'logs'/f'{m}_{r}_seed42.json'; j=read_json(p); assert j['status']=='completed'
            data['logs'][str(p.relative_to(G))]={'keys':list(j),'training_seconds':j['train_seconds']}
        for m in OURS[1:]:
            p=arm_path(m,r); inspect(p,[('source_keys',KEYS[s]),('held_keys',KEYS[h])]); lp=p.parent.parent/'logs'/f'{m}_{r}.json'; j=read_json(lp); assert j['status']=='completed'
            data['logs'][str(lp.relative_to(G))]={'keys':list(j)}
            if m!='freqtime_mix': inspect(p.with_name(p.stem+'_routed.npz'),[('held_keys',KEYS[h])])
    inspect(OLD,[('keys',KEYS)]); inspect(V1/'ours_E01_E03_pred.npz',[('keys',KEYS)])
    for p in (LEDGER,V1/'unified_dual_head_E01_E03.json',C1/'step20c1_E01_E03.json',C2/'step20c2_E01_E03.json'):
        j=read_json(p); assert tuple(j['protocol']['rooms'])==ROOMS
        data['archives'][str(p.relative_to(G))]={'json_keys':list(j)}
    for k in KEYS:
        p=guard(DATA.joinpath(*k,'ground_truth.npy')); x=np.load(p,mmap_mode='r',allow_pickle=False)
        assert x.shape==(297,17,3) and x.dtype.kind=='f'
        data['ground_truth'][str(p.relative_to(DATA))]={'shape':x.shape,'dtype':str(x.dtype)}
    p=guard(GRA/'run_probe.py'); lines=p.read_text(encoding='utf-8').splitlines()
    data['source_helpers']['decompose']={'file':str(p.relative_to(G)),'line':next(i for i,v in enumerate(lines,1) if v.startswith('def decompose(')),
      'axis_convention':'XYZ indices preserved; physical axis names per P1 protocol, not inferred from function'}
    data['source_helpers']['prototypes']='No separate relative/root bank in selected prediction archives; rebuild from allowlisted GT and source fit.'
    assert not GUARD.search(json.dumps(data,ensure_ascii=False))
    dump('artifact_manifest.json',data)
    print('Manifest:',len(data['archives']),'artifacts,',len(data['logs']),'logs,',len(data['ground_truth']),'ground-truth headers',flush=True)

if __name__=='__main__': main()
