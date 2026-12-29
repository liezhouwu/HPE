"""K=9 same-room single-seed native-amplitude FreqTimeNet oracle.

The historical 104K neural branch uses 5x24x50 amplitude spectra, not TF105
vectors. Its independent TF105 feature classifier is not part of this oracle.
Run in an isolated process to avoid shadowing the historical protocol modules.
"""
import argparse
import json
import sys
from time import perf_counter

from config import OUT, GEOPROTO, KEYS, FRAMES, ROOMS, PERSONS, SEED, atomic, audit, safe
import numpy as np
import torch


def run(mode, device):
    sys.path.insert(0,str(safe(GEOPROTO)))
    import protocol
    import train
    from losses import geometry
    from routing import prototypes, relative

    np.testing.assert_array_equal(protocol.KEYS,KEYS)
    np.testing.assert_array_equal(protocol.TARGET_FRAMES,FRAMES)
    base = OUT/mode
    protocol.OUT = base
    train.configure(device)
    x, gt = protocol.features(), protocol.ground_truth()
    picks = {}
    for room in ROOMS:
        log = json.loads(safe(GEOPROTO/'logs'/f'geo_proto_e2e_{room}.json').read_text(encoding='utf8'))
        if log['room'] != room or log['smoke'] or log['epochs'] != train.EPOCHS:
            raise ValueError('Incorrect historical training recipe')
        picks[room] = log['training']
    forbidden = (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.instancenorm._InstanceNorm)
    arm = 'geo_proto_e2e'
    qids = list(range(2 if mode=='smoke' else 30))
    epochs = 2 if mode=='smoke' else train.EPOCHS
    durations, logits, rel, parameters, configs = [], [], [], [], {}
    for q in qids:
        started = perf_counter()
        room = ROOMS[q//10]
        hold = q*27+np.arange(27)
        fit = np.flatnonzero((protocol.ROOM==room)&(np.arange(810)//27!=q))
        if len(fit)!=243 or np.intersect1d(fit//27,hold//27).size:
            raise ValueError('K=9 subject split invalid')
        pick = picks[room]
        params = tuple(pick['params'])
        t,g = (pick['selection'][k] for k in ('T','gamma0'))
        if not np.isfinite([t,g]).all() or t<=0 or not 0<=g<=1:
            raise ValueError('Invalid archived CNN routing constants')
        trained,_ = train.fit(x,fit,geometry(gt,fit),arm,params,SEED,epochs,device,
                              base/'checkpoints'/str(device).replace(':','_')/f'{PERSONS[q]}.pt')
        if any(isinstance(m,forbidden) for m in trained[0].modules()):
            raise ValueError('Normalization outside oracle protocol')
        parameters.append(sum(p.numel() for p in trained[0].parameters()))
        z = train.logits(trained,x[hold])
        _,_,const,bank = prototypes(gt,fit,fit)
        v = np.concatenate((np.zeros((27,1,3)),relative(z/t,const,bank,g)*1000.),axis=1)
        logits.append(z)
        rel.append(v)
        configs[room] = dict(wd=params[0],dropout=params[1],lambda_pose=params[2],T=t,gamma0=g)
        durations.append(perf_counter()-started)
        print(f'K9 {PERSONS[q]} {epochs} epochs: {durations[-1]:.2f}s',flush=True)
    atomic(base/'k9_predictions.npz',lambda f: np.savez_compressed(f,subjects=qids,keys=KEYS.reshape(30,27,3)[qids],
           frames=FRAMES,epochs=epochs,seed=SEED,logits=logits,rel=rel,seconds=durations,params=parameters,
           configs=json.dumps(configs),device=str(device),gt=gt.reshape(30,27,50,17,3)[qids].astype(np.float32)))


if __name__=='__main__':
    sys.addaudithook(audit)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('smoke','full'),required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args()
    run(args.mode,torch.device(args.device))
