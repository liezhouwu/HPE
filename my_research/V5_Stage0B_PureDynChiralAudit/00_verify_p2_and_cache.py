"""Join native P2 archive indices to cache clip keys and verify the frozen baseline."""
from common import *


def verify():
    data,manifest = load_cache()
    # Verify the historic row-to-key recipe from source without importing its raw-data loader.
    tree = ast.parse(P2_IO.read_text(encoding='utf-8-sig'))
    expected = {'ROOM_ID':'ALL // 270','SUBJECT':'ALL // 27 + 1','SLOT':'ALL % 27 + 1'}
    actual = {n.targets[0].id:ast.unparse(n.value) for n in tree.body if isinstance(n,ast.Assign)
              and isinstance(n.targets[0],ast.Name)}
    if any(actual.get(k)!=v for k,v in expected.items()) or ast.literal_eval(actual['ROOMS'])!=ROOMS:
        raise ValueError(f'Unexpected P2 archive index mapping: {actual.get("ROOMS")}')
    index = {key:i for i,key in enumerate(KEYS)}
    seen = set()
    p2 = np.empty((810,50,17,3),dtype=np.float64)
    for room in ROOMS:
        path = ARCHIVE/f'unsup_geo_proto_{room}.npz'
        if path.resolve()!=path:
            raise ValueError(f'Redirected P2 archive: {path}')
        with np.load(path,allow_pickle=False) as pack:
            native = pack['held_rows']
            pred = pack['pred_routed'].astype(np.float64)
            if (str(pack['held_room'])!=room or bool(pack['smoke']) or native.shape!=(270,) or native.dtype.kind not in 'iu'
                or pred.shape!=(270,50,17,3) or not np.isfinite(pred).all() or not np.array_equal(pack['target_frames'],TARGET)):
                raise ValueError(f'Invalid P2 archive: {room}')
            for n,pose in zip(native,pred,strict=True):
                if not 0<=n<810:
                    raise ValueError(f'P2 row out of scope: {n}')
                key = (ROOMS[n//270],f'S{n//27+1:02}',f'A{n%27+1:02}')
                if key[0]!=room or key in seen:
                    raise ValueError(f'Invalid P2 join key: {key}')
                seen.add(key)
                p2[index[key]] = pose-pose[:,:1]
    if seen!=index.keys():
        raise ValueError('P2 join incomplete')
    gt = data['gt_rel_50'].astype(np.float64)
    values = subjects(pose_errors(p2,gt),np.arange(810)).mean(0)
    collapsed = pose_errors(centers(p2)[:,None],gt)
    static_delta = float(np.max(np.abs(p2-p2[:,:1])))
    gmed_rel = float(subjects(collapsed,np.arange(810)).mean(0)[0])
    np.testing.assert_allclose(values,(112.536,98.477,103.633),atol=.02,rtol=0)
    if static_delta>1e-6 or abs(gmed_rel-values[0])>1e-8:
        raise ValueError('P2 is not temporally constant')
    mu = centers(gt)[:,None]
    residual = gt-mu
    data.update(gt=gt,p2=p2,mu_gt=mu,d_gt=residual)
    report = dict(status='PASS',clips=810,subjects=30,field='pred_routed pelvis-relative',
                  rel_pa_rpa_mm=values.tolist(),gmed_self_rel_mm=gmed_rel,p2_max_temporal_delta_mm=static_delta,
                  zero_dyn_res_err_mm=float(np.linalg.norm(residual,axis=-1).mean()),
                  d_gt_max_abs_time_mean_mm=float(np.abs(residual.mean(1)).max()),
                  cache_source_hash=manifest['source_hash'],opened_mat_count=0)
    return data,report


if __name__=='__main__':
    guarded_runs()
    _,report=verify()
    write(ROOT/'reports'/'p2_cache_verification.json',report)
    print(json.dumps(report,indent=2))
