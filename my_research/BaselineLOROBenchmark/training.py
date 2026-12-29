"""Shared strict LORO training loop. Entry points run in isolated processes."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from loro_splits import (HERE, DATASET_ROOT, ROOMS, KEY_ARRAY, TARGET_FRAMES, fold_indices,
                         load_prediction, save_fold_prediction)
from recipes import RECIPES, build, optimizer, lr_factor, training_frames
from wifi_frames import FrameStore, Frames, ClipBatches

STRATEGY='A_fit_select'
MODE='native_abs'


def write_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def save_state(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def loader(ds, size, device, **opts):
    return DataLoader(ds, batch_size=size, num_workers=0, pin_memory=device.type=='cuda',**opts)


def pose(x):
    if x.ndim!=3 or x.shape[1:]!=(17,3):
        raise ValueError(f'Expected [batch,17,3] model output; got {x.shape}')
    return x.float()


def selected_error(net,forward,ds,device,batch):
    net.eval(); total=0.; n=0
    with torch.inference_mode():
        for x,y in loader(ds,batch,device):
            p=pose(forward(x.to(device,non_blocking=True)))
            total+=float((p-y.to(device,non_blocking=True)).norm(dim=-1).mean(1).sum()); n+=len(y)
    if not np.isfinite(total): raise FloatingPointError('Nonfinite select MPJPE')
    return total*1000/n


def predict(net,forward,ds,device,batch):
    net.eval(); chunks=[]
    with torch.inference_mode():
        for x in loader(ds,batch,device):
            chunks.append(pose(forward(x.to(device,non_blocking=True))).cpu().numpy())
    return np.concatenate(chunks).reshape(len(ds.rows),len(ds.frames),17,3)*1000.


def mae_loss(forward,x,y,epoch,epochs):
    recon,mask,features,projected=forward(torch.cat((x,y)))
    n=len(x); recon_loss=((recon[:n].float()-x).square()*mask[:n]).mean()/.8
    latent=F.normalize(features[:n].float(),dim=1)
    uniform=(latent@latent.T).masked_fill(torch.eye(n,dtype=torch.bool,device=x.device),0).square().mean()
    logits=projected[:n].float()@projected[n:].float().T/.5
    weight=.0001+.0099*(epoch-1)/max(1,epochs-1)
    return recon_loss+.01*uniform+weight*F.cross_entropy(logits,torch.arange(n,device=x.device))


def train_epoch(model,stage,net,forward,train,device,opt,scaler,epoch,epochs,seed,smoke):
    net.train(); opt.zero_grad(set_to_none=True)
    if model in ('metafipp','hpeli') or (model=='dtpose' and stage.loss!='pair'):
        batches=DataLoader(train,batch_sampler=ClipBatches(train,stage.micro,seed+epoch-1),
                           num_workers=0,pin_memory=device.type=='cuda')
    else:
        rng=torch.Generator().manual_seed(seed+epoch-1)
        count=min(len(train),stage.steps*stage.micro) if stage.steps else len(train)
        sampler=RandomSampler(train,generator=rng,num_samples=count)
        batches=loader(train,min(stage.micro,16) if smoke else stage.micro,device,sampler=sampler)
    precision=getattr(torch,stage.precision)
    accumulation=stage.batch//stage.micro
    total=n=pending=0; started=time.perf_counter()
    for i,(x,y) in enumerate(batches,1):
        x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
        with torch.autocast(device.type,dtype=precision,enabled=device.type=='cuda' and precision!=torch.float32):
            if stage.loss=='pair': loss=mae_loss(forward,x,y,epoch,epochs)
            else:
                diff=pose(forward(x))-y
                loss=diff.square().mean() if stage.loss=='mse' else diff.norm(dim=-1).mean()
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {i}')
        n+=len(x); pending+=len(x); total+=float(loss.detach())*len(x)
        scaler.scale(loss*(len(x)/stage.batch)).backward()
        if i%accumulation==0 or i==len(batches) or smoke:
            scaler.unscale_(opt)
            for p in net.parameters():
                if p.grad is not None and pending!=stage.batch: p.grad.mul_(stage.batch/pending)
            if model=='graphposefi': torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); pending=0
        if i%500==0:
            print(f'{model}/{stage.name} epoch {epoch}/{epochs} batch {i}/{len(batches)} loss={total/n:.6f} seconds={time.perf_counter()-started:.1f}',flush=True)
        if smoke: break
    return total/n


def train_stage(model, stage, previous, store, fold, args, out, device, records, tag):
    net,forward=build(model,stage,previous)
    net.to(device)
    opt=optimizer(net,stage)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and stage.precision=='float16')
    epochs=1 if args.smoke else (args.epochs or stage.epochs) if stage.name=='pose' else stage.epochs
    train_rows=fold['fit'][:2] if args.smoke else fold['fit']
    select_rows=fold['select'][:2] if args.smoke else fold['select']
    frames=tuple(training_frames(stage))
    train=Frames(store,train_rows,frames[:32] if args.smoke else frames,'pair' if stage.loss=='pair' else 'label')
    val=None if stage.loss=='pair' else Frames(store,select_rows,TARGET_FRAMES[:2] if args.smoke else TARGET_FRAMES,'label')
    recipe=dict(model=model,stage=stage.name,epochs=epochs,seed=args.seed,smoke=args.smoke,held_room=tag.split('_')[1],
                fit=KEY_ARRAY[train_rows].tolist(),select=KEY_ARRAY[select_rows].tolist())
    last=out/'checkpoints'/tag/f'{stage.name}_last.pt'
    bestfile=last.with_name(f'{stage.name}_best.pt')
    history=[]; best=float('inf'); best_epoch=0
    if last.exists() and not args.force and not args.smoke:
        data=torch.load(last,map_location='cpu',weights_only=True)
        if data['recipe']!=recipe: raise ValueError(f'Resume recipe differs: {last}; use --force')
        net.load_state_dict(data['model']); opt.load_state_dict(data['optimizer']); scaler.load_state_dict(data['scaler'])
        history=data['history']; best=data['best']; best_epoch=data['best_epoch']
        torch.set_rng_state(data['rng']); torch.cuda.set_rng_state(data['cuda_rng']) if device.type=='cuda' else None
        del data
    records[stage.name]=history
    for epoch in range(len(history)+1,epochs+1):
        start=time.perf_counter()
        lr=stage.lr*lr_factor(stage,epoch-1,epochs)
        for group in opt.param_groups: group['lr']=lr
        loss=train_epoch(model,stage,net,forward,train,device,opt,scaler,epoch,epochs,args.seed,args.smoke)
        val_mm=selected_error(net,forward,val,device,stage.micro) if val is not None and (epoch in (1,epochs) or epoch%stage.interval==0) else None
        if val_mm is not None and val_mm<best:
            best,best_epoch=val_mm,epoch
            save_state(bestfile,{'epoch':epoch,'recipe':recipe,'model':net.state_dict()})
        row=dict(epoch=epoch,train_loss=loss,select_mpjpe_mm=val_mm,seconds=time.perf_counter()-start,lr=lr)
        history.append(row)
        if not args.smoke:
            save_state(last,dict(recipe=recipe,history=history,model=net.state_dict(),optimizer=opt.state_dict(),
                                 scaler=scaler.state_dict(),best=best,best_epoch=best_epoch,rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None))
        write_json(out/'logs'/f'{tag}.json',dict(status='training',mode=MODE,strategy=STRATEGY,stages=records))
        print(f'{tag} {stage.name} epoch {epoch}/{epochs}: train={loss:.6f}, select_mm={val_mm}, {row["seconds"]:.1f}s',flush=True)
    if val is not None:
        data=torch.load(bestfile,map_location='cpu',weights_only=True)
        if data['recipe']!=recipe or data['epoch']!=best_epoch: raise ValueError(f'Invalid best checkpoint: {bestfile}')
        net.load_state_dict(data['model'])
    return net,forward,best_epoch or epochs


def run_fold(model,room,args,device):
    fold=fold_indices(room)
    out=HERE/'smoke_outputs' if args.smoke else HERE
    tag=f'{model}_{room}_seed{args.seed}'
    output=out/'predictions'/f'{tag}.npz'
    if output.exists() and not args.force:
        rec=load_prediction(output,room)
        if rec['model'].item()==model and rec['seed'].item()==args.seed and rec['smoke'].item()==args.smoke and rec['epochs'].item()==(1 if args.smoke else args.epochs or RECIPES[model][-1].epochs):
            print(f'{tag}: valid prediction exists',flush=True); return
        raise ValueError(f'Saved prediction recipe differs: {output}; use --force')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    records={}; store=FrameStore(args.dataset)
    store.prepare(np.r_[fold['fit'][:2],fold['select'][:2]] if args.smoke else fold['source'],f'{tag} source')
    net=None
    for stage in RECIPES[model]:
        net,forward,best_epoch=train_stage(model,stage,net,store,fold,args,out,device,records,tag)
        gc.collect(); torch.cuda.empty_cache()
    # Held features are opened only after source selection is frozen.
    store.prepare(fold['held'],f'{tag} inference')
    held=Frames(store,fold['held'],TARGET_FRAMES,'unlabeled')
    pred=predict(net,forward,held,device,RECIPES[model][-1].micro)
    seconds=sum(r['seconds'] for h in records.values() for r in h)
    save_fold_prediction(output,pred,KEY_ARRAY[fold['held']],MODE,STRATEGY,best_epoch,seconds,
                         model=model, seed=args.seed, smoke=args.smoke, epochs=1 if args.smoke else args.epochs or RECIPES[model][-1].epochs)
    write_json(out/'logs'/f'{tag}.json',dict(status='completed',mode=MODE,strategy=STRATEGY,
               train_seconds=seconds,best_epoch=best_epoch,stages=records))
    print(f'{tag}: saved {output}',flush=True)


def main(model):
    ap=argparse.ArgumentParser(description=f'Train {model} using strict MM-Fi LORO')
    ap.add_argument('--held-room',choices=(*ROOMS,'all'),default='all')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    ap.add_argument('--dataset',type=Path,default=DATASET_ROOT)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--epochs',type=int,help='Override pose training epoch budget; pretraining keeps its official budget')
    ap.add_argument('--force',action='store_true')
    args=ap.parse_args()
    if args.epochs is not None and args.epochs<1: ap.error('--epochs must be positive')
    torch.set_num_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available(): ap.error('CUDA unavailable')
    if args.device=='cuda': torch.backends.cudnn.benchmark=False
    device=torch.device(args.device); failed=False
    for room in ROOMS if args.held_room=='all' else (args.held_room,):
        try: run_fold(model,room,args,device)
        except Exception:
            failed=True
            base=HERE/'smoke_outputs' if args.smoke else HERE
            log=base/'logs'/f'{model}_error.txt'; log.parent.mkdir(parents=True,exist_ok=True)
            text=traceback.format_exc()
            with log.open('a',encoding='utf-8') as f: f.write(f'\n{room}, seed {args.seed}\n{text}')
            print(text,flush=True)
        finally:
            gc.collect(); torch.cuda.empty_cache()
    return int(failed)
