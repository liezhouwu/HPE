"""Audit archived native P2 predictions and report prerequisites for exact ablations."""
import argparse
import time
from common import *

ARMS=('D1_ref_P2','D1_lag0_amp_P2head','D1_lag4_amp_P2head','D1_lag4_conj_raw_P2head','D1_lag4_conj_clutterfree_P2head')
METRICS=('Rel','PA','rPA','static_err','dyn_res_err')


def clutterfree(x):
    centered=x-np.median(x,axis=1,keepdims=True)
    scale=np.sqrt(np.square(centered).mean(axis=(1,2),keepdims=True)).clip(1e-6)
    return centered/scale


def archive(data,mode):
    start=time.perf_counter()
    asset=json.loads((REPORT/'asset_manifest.json').read_text(encoding='utf-8'))
    actual=[]
    for room in (ROOMS[:1] if mode=='smoke' else ROOMS):
        entry=asset['p2']['predictions'][room]
        path=assets.P2/'predictions'/f'unsup_geo_proto_{room}.npz'
        assert Path(entry['path'])==path and path.resolve()==path
        with np.load(path,allow_pickle=False) as saved:
            rows=saved['held_rows']; assert np.array_equal(rows,np.flatnonzero(ROOM==room))
            assert np.array_equal(saved['target_frames'],TARGET)
            output=saved['pred_routed'].astype(float)
            rel=output-output[:,:,:1]
            assert rel.shape==(len(rows),50,17,3) and np.isfinite(rel).all()
        actual.append((rows,rel))
    rows,rel=(np.concatenate(v) for v in zip(*actual))
    gt=data['gt_rel_50'][rows]
    gmed=centers(rel)
    base=errors(rel,gt,components=True)
    def score(x,g=ACTIONS):
        return dict(zip(METRICS,subject_mean(x,g,rows)))
    controls=dict(normal=score(base),gmed_self=score(errors(gmed[:,None],gt,components=True)),
                  output_time_reverse=score(errors(rel[:,::-1],gt,components=True)),input_frame_shuffle=None,
                  A06_static_err=score(base,('A06',))['static_err'])
    save=REPORT/f'd1_ref_p2_{mode}_predictions.npz'
    np.savez_compressed(save,clip_index=rows,target_frames=TARGET,pred_rel_50=rel.astype(np.float32))
    reason='Native P2 requires 5-channel 24-bin maps, a separate TF branch, and source absolute root-YZ training targets. The authorized cache holds 18-band pooled root-relative features.'
    result=dict(status='ARCHIVE_ONLY_EXACT_ABLATIONS_BLOCKED',mode=mode,rooms=list(np.unique(ROOM[rows])),
                original_seeds=[42,43,44],reference_protocol='archived fused ensemble',n_subjects=len(set(PERSON[rows])),
                bn_modules=0,instance_norm_modules=0,arms={ARMS[0]:dict(status='ARCHIVED',parameters=asset['p2']['parameters'],
                                                                          controls=controls,predictions=save.name,
                                                                          wall_s=time.perf_counter()-start,
                                                                          input_shuffle_blocker='Archive has predictions/logits, with no executable trained weights.')},
                opened_mat_count=0)
    for arm in ARMS[1:]:
        result['arms'][arm]=dict(status='BLOCKED_MISSING_INPUT',reason=reason+(' Lag=0 amplitude arrays are also absent.' if arm==ARMS[1] else ''))
    write(f'd1_{mode}_report.json',result)
    table=['# D1 原版 P2 归档核对','','| 臂 | Rel | PA | rPA | static_err | A06 static_err | gmed_self Rel |','|---|---:|---:|---:|---:|---:|---:|']
    vals=[*list(controls['normal'].values())[:4],controls['A06_static_err'],controls['gmed_self']['Rel']]
    table.append(f'| {ARMS[0]} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    for arm in ARMS[1:]:
        table.append(f'| {arm} | — | — | — | — | — | — |')
    table.extend(['',('P2 参考使用历史三个成员的 logits 集成；smoke 仅核对 E01。' if mode=='smoke' else 'P2 参考使用历史三个成员的 logits 集成，归档评测覆盖 E01–E03 共 30 人、810 段。'),'',reason,'',
                  'lag=0 幅值谱缺失。输入帧打乱依赖可执行的历史权重。'])
    write(f'd1_{mode}_summary.md','\n'.join(table)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('smoke','full'),default='smoke')
    mode=p.parse_args().mode
    guarded_runs()
    result=archive(assets.scan_cache()[1],mode)
    print(result['status'])
    if mode=='full':
        raise SystemExit(2)
