"""Unmodified Step 20b model recipes, adapted to a source-only Strategy A split."""
import argparse
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from e04_io import (Access, BENCH, BL, FIT, FRAMES, FrameStore, HELD, KEYS, MODELS, SEEDS, SELECT,
                    VERSION, install_data_guard, load_prediction, output, prediction_path, run_lock,
                    save_npz, source_pose, write_json)


def baseline_modules():
    sys.path.insert(0,str(BL))
    import training, recipes, wifi_frames
    sys.path.pop(0)
    if not all(Path(m.__file__).parent==BL for m in (training,recipes,wifi_frames)):
        raise ImportError('Unexpected Step 20b adapter module')
    # BaselineLOROBenchmark was moved into gemini; the official my_work dirs were not.
    recipes.BENCH=BENCH
    training.write_json=write_json
    return training,recipes,wifi_frames


def source_train(access,model,seed,device,training,recipes,store,tag):
    torch=training.torch
    # Same loader semantics and optimizer/schedule as Step 20b, with a stage-scoped store.
    class SourceFrames(torch.utils.data.Dataset):
        def __init__(self,store,rows,frames,kind):
            self.store,self.rows,self.frames,self.kind=store,tuple(rows),tuple(frames),kind
            if any(not 0<=r<810 for r in self.rows) or kind not in ('label','pair'):
                raise PermissionError('Baseline source loader received a target row or unknown kind')
            self.poses=[source_pose(r,access).astype(np.float32) for r in self.rows] if kind=='label' else None
        def __len__(self): return len(self.rows)*len(self.frames)
        def __getitem__(self,index):
            j,i=divmod(index,len(self.frames)); row,frame=self.rows[j],self.frames[i]
            return self.store.frame(row,frame),(self.poses[j][frame] if self.kind=='label' else self.store.frame(row,frame+1))
    training.Frames=SourceFrames
    if access.smoke:
        # Preserve two epochs including best-checkpoint selection; only one minibatch/epoch.
        original=training.train_epoch
        def one_batch(*args): return original(*args[:-1],True)
        training.train_epoch=one_batch
    fit=FIT if not access.smoke else FIT[:2]; select=SELECT if not access.smoke else SELECT[:2]
    store.prepare(np.r_[fit,select]); records={}; net=None
    args=SimpleNamespace(smoke=False,epochs=None,force=False,seed=seed)
    for stage in recipes.RECIPES[model]:
        s=replace(stage,epochs=2) if access.smoke else stage
        net,forward,best=training.train_stage(model,s,net,store,dict(fit=fit,select=select),args,access.out,device,records,tag)
    return net.eval(),forward,best,records


def run(access,model,seed,device_name):
    training,recipes,wifi=baseline_modules(); torch=training.torch
    torch.set_num_threads(1)
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cudnn.benchmark=False
    tag=f'{model}_E04_seed{seed}'
    with run_lock(access.out,tag):
        dest=prediction_path(access,tag)
        if dest.is_file():
            load_prediction(access,tag,(seed,)); print(f'{tag}: verified completed result'); return
        start=perf_counter(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        store=FrameStore(access,wifi.normalize_frames)
        net,forward,best,records=source_train(access,model,seed,device,training,recipes,store,tag)
        if device.type=='cuda': torch.cuda.synchronize()
        epochs=2 if access.smoke else recipes.RECIPES[model][-1].epochs
        result=dict(tag=tag,model=model,seed=seed,epochs=epochs,mode=access.mode,version=VERSION,device=device_name,
                    strategy='A_fit_select',modality='wifi_only',best_epoch=best,stages=records,
                    fit_clips=2 if access.smoke else len(FIT),select_clips=2 if access.smoke else len(SELECT),
                    source_wall_seconds=perf_counter()-start,
                    train_seconds=sum(v['seconds'] for rows in records.values() for v in rows))
        write_json(access.out/'logs'/f'{tag}_frozen.json',dict(result,status='source_frozen'))
        access.frozen(tag); t=perf_counter(); store.prepare(HELD)
        predictions=[]
        with torch.inference_mode():
            assert not net.training
            for row in HELD:
                # Frames may batch within one clip only; no online state or cross-clip normalization.
                batch=np.stack([store.frame(row,f) for f in FRAMES]); x=torch.as_tensor(batch,device=device)
                mm=torch.cat([training.pose(forward(b)).cpu() for b in x.split(recipes.RECIPES[model][-1].micro)]).numpy()*1000.
                predictions.append(mm)
                if len(predictions)%50==0: print(f'{tag}: inferred {len(predictions)}/270',flush=True)
        pred=np.stack(predictions); assert pred.shape==(270,50,17,3) and np.isfinite(pred).all()
        write_json(access.out/'logs'/f'{tag}.json',dict(result,status='completed',inference_wall_seconds=perf_counter()-t,
                                                        wall_seconds=perf_counter()-start))
        save_npz(dest,version=VERSION,mode=access.mode,tag=tag,seeds=(seed,),keys=KEYS[HELD],target_frames=FRAMES,pred=pred)
        load_prediction(access,tag,(seed,)); print(dest,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=(*MODELS,'all'),required=True); p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--smoke',action='store_true'); p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=p.parse_args()
    if args.smoke and (args.model!='hpeli' or args.seed!=42): p.error('Smoke is restricted to the HPE-Li++ seed-42 check')
    if args.model=='all':
        # Top-level processes are isolated so conflicting official `models` imports cannot mix.
        for m in MODELS:
            subprocess.run([sys.executable,'-B','-u',__file__,'--model',m,'--seed',str(args.seed),'--device',args.device],check=True)
        return
    access=Access('smoke' if args.smoke else 'full'); install_data_guard(access)
    run(access,args.model,args.seed,args.device)


if __name__=='__main__': main()
