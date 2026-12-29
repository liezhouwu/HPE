"""Quantify frozen branch performance and class collapse in each target room."""
import numpy as np
from scipy.special import xlogy
from audit_common import ACTIONS, BRANCHES, ROOMS, collect, load, route, save_json


def marginal(p):
    hard = np.bincount(p.argmax(1),minlength=27)/len(p)
    soft = p.mean(0)
    top = np.argsort(-hard,kind='stable')[:5]
    def distances(q):
        return dict(tv=float(np.abs(q-1/27).sum()/2),kl=float(xlogy(q,27*q).sum()),mass=q.tolist())
    return dict(coverage=int((hard>0).sum()),top5=[dict(action=ACTIONS[i],count=int(round(hard[i]*len(p))),
                    fraction=float(hard[i])) for i in top],top5_share=float(hard[top].sum()),
                hard=distances(hard),soft=distances(soft))


def diagnose(data):
    result = {}
    for branch in BRANCHES:
        packets, rooms, raw_means, contrast_means = [], {}, [], []
        bias_rms = {}
        for room,fold in data['folds'].items():
            z = fold['target'][branch]
            pose,p = route(z,branch,fold)
            if branch=='Fused':
                pose = data['frozen']['ours_v2'][fold['held']]
            packets.append((fold['held'],pose,p))
            rooms[room] = marginal(p)
            raw_means.append(z.mean(0))
            contrast_means.append((z-z.mean(1,keepdims=True)).mean(0))
            source = fold['inner'][branch]
            offset = contrast_means[-1]-(source-source.mean(1,keepdims=True)).mean(0)
            bias_rms[room] = float(np.sqrt((offset**2).mean()))
        raw = np.asarray(raw_means)
        contrast = np.asarray(contrast_means)
        result[branch] = dict(scores=collect(packets,data),marginals=rooms,
                              raw_logit_mean_by_room=dict(zip(ROOMS,raw.tolist())),
                              contrast_logit_mean_by_room=dict(zip(ROOMS,contrast.tolist())),
                              cross_room_sd_by_class=raw.std(0).tolist(),
                              contrast_cross_room_sd_by_class=contrast.std(0).tolist(),
                              contrast_cross_room_sd_rms=float(np.sqrt(contrast.var(0).mean())),
                              held_minus_inner_contrast_rms=bias_rms)
    return result


if __name__ == '__main__':
    data = load()
    result = diagnose(data)
    save_json('part1_branch_diag.json',dict(branches=result,validation=data['validation'],
              provenance=dict(cnn='GeoProtoFreqTime geo_proto_e2e FreqTimeNet(mix=True), seeds 42/43/44',
                              tf_features=data['tf'] is not None,files=data['inputs'])))
    for name,value in result.items():
        print(name,value['scores']['overall'],flush=True)
