"""Train both H2b TCN arms and merge the ridge and TCN OOF reports."""
import argparse
import copy
import json
import time

import numpy as np
import torch

from h2b_common import (BASE, FRAMES, FULL, GATED, KEYS, NOCOND, OUT, PERSON, ROOMS,
                        add_delta, center, derange, evaluate, load_inputs, paired, relative,
                        shuffle_frames, splits, write, write_json)
from model_tcn_dyn_residual import DynTCN, objective, pad_pelvis
from report_h2b import render


def augment(x, gt, generator):
    shifts = torch.randint(-2,3,(len(x),1),generator=generator,device=x.device)
    frames = (torch.arange(50,device=x.device)[None]+shifts) % 50
    rows = torch.arange(len(x),device=x.device)[:,None]
    x = x[rows,frames]
    noise = torch.randn(x.shape,generator=generator,device=x.device)*.015
    x = x+noise
    return x-x.mean(1,keepdim=True), gt[rows,frames]


def train(x, probs, base, gt, conditioned, args, seed, label):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=args.device).manual_seed(seed+1000)
    model = DynTCN(conditioned).to(args.device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=2e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    x, probs, base, gt = [torch.as_tensor(v,device=args.device,dtype=torch.float32)
                          for v in (x,probs,base,gt)]
    traces = []
    diagnostics = []
    # Compare the same source recordings without stochastic augmentation or dropout.
    monitor_ids = np.random.default_rng(seed).choice(len(x), min(64, len(x)), replace=False)

    @torch.no_grad()
    def monitor(epoch):
        delta = ema(x[monitor_ids].transpose(1,2),probs[monitor_ids])
        pred = base[monitor_ids]+pad_pelvis(delta)
        row = dict(epoch=epoch, gain=1.+ema.alpha_gate.item(),
                   residual_rms_mm=delta.square().mean().sqrt().item(),
                   source_mpjpe_mm=torch.linalg.vector_norm(pred-gt[monitor_ids],dim=-1).mean().item())
        diagnostics.append(row)
        return row

    monitor(0)
    for epoch in range(1,args.epochs+1):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0,len(x),32):
            ids = order[start:start+32]
            a,b = augment(x[ids],gt[ids],generator)
            optimizer.zero_grad(set_to_none=True)
            delta = model(a.transpose(1,2),probs[ids])
            loss = objective(delta,base[ids],b)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),.01)
            losses.append(loss.detach())
        schedule.step()
        value = torch.stack(losses).mean().item()
        if not np.isfinite(value):
            raise FloatingPointError(f'Nonfinite loss in {label}, epoch {epoch}')
        traces.append(value)
        if epoch in (1,args.epochs) or epoch % 10 == 0:
            row = monitor(epoch)
            print(f"{label} epoch {epoch}/{args.epochs} loss={value:.6f} "
                  f"source_ema_mpjpe={row['source_mpjpe_mm']:.4f}mm "
                  f"residual_rms={row['residual_rms_mm']:.4f}mm gain={row['gain']:.4f}",flush=True)
    return ema, traces, diagnostics


@torch.inference_mode()
def infer(model, x, probs, device):
    x, probs = [torch.as_tensor(v,device=device,dtype=torch.float32) for v in (x,probs)]
    out = torch.cat([model(xx.transpose(1,2),pp) for xx,pp in zip(x.split(64),probs.split(64))])
    if not torch.isfinite(out).all() or out.mean(1).abs().max().item() >= 1e-5:
        raise ValueError('Invalid TCN temporal residual')
    return out.cpu().numpy()


def run(args):
    ridge = json.loads((OUT/'arm1_ridge_results.json').read_text(encoding='utf8'))
    if ridge['version'] != 'h2b-ridge-v1' or tuple(ridge['rooms']) != ROOMS or ridge['clips'] != 810:
        raise ValueError('Incompatible Arm 1 result')
    data = load_inputs()
    x, gt = data['x'], relative(data['gt'])
    variants = (NOCOND,) if args.no_cond else (FULL,NOCOND,'label_shuffle')
    deltas = {arm:np.full_like(data['target'],np.nan) for arm in variants}
    folds = {arm:{} for arm in variants}
    for i,(room,source,held) in enumerate(splits()):
        base, p = data['source_routes'][room]
        scale = x[source].std(axis=(0,1)).clip(min=1e-5)
        sx, hx = (center(x[idx]/scale).astype(np.float32) for idx in (source,held))
        source_gt = gt[source]
        for arm in variants:
            y = source_gt
            if arm == 'label_shuffle':
                y = source_gt.mean(1,keepdims=True).copy()
                y = np.broadcast_to(y,source_gt.shape).copy()
                y[:,:,1:] += data['target'][source[derange(len(source),42+i)]]
            started = time.monotonic()
            model, loss, diagnostics = train(sx,p,base,y,arm != NOCOND,args,args.seed+10*i,f'{arm} {room}')
            deltas[arm][held] = infer(model,hx,data['probs'][held],args.device)
            folds[arm][room] = dict(loss=loss,ema_gain=float(1.+model.alpha_gate.item()),
                                    source_diagnostics=diagnostics,
                                    seconds=time.monotonic()-started,
                                    parameters=sum(w.numel() for w in model.parameters()),
                                    source_subjects=np.unique(PERSON[source]).tolist())
    if FULL in deltas:
        deltas['recording_frame_shuffle'] = shuffle_frames(deltas[FULL])
    for arm,delta in deltas.items():
        if not np.isfinite(delta).all():
            raise ValueError(f'Incomplete OOF: {arm}')
    poses = {k:add_delta(data['base'],d) for k,d in deltas.items()}
    scores = {k:evaluate(v,data) for k,v in poses.items()}
    tcn = dict(epochs=args.epochs,smoke=args.smoke,seed=args.seed,device=str(args.device),folds=folds,
               scores=scores,tests=[],oof_file='arm2_tcn_oof.npz',
               parameterization='100mm*(1+alpha_gate)*zero_init_head')
    combined = dict(ridge['scores'])
    for key in ('recording_frame_shuffle','label_shuffle'):
        combined[f'Arm1_{key}'] = combined.pop(key)
    for key,row in scores.items():
        combined[key if key in (FULL,NOCOND) else f'Arm2_{key}'] = row
    if FULL in scores:
        for family,right in ((2,BASE),(3,'Arm2_recording_frame_shuffle'),(4,NOCOND)):
            tcn['tests'].extend(paired(combined,family,FULL,right,data['metric']))
    folder = OUT/'gate_fix'
    if args.smoke:
        folder /= 'smoke'
    if args.no_cond:
        folder /= 'no_cond'
    result = dict(version='h2b-gate-fix-v1', rooms=ROOMS, n_subjects=30, clips=810,
                  ridge=ridge,tcn=tcn,tests=[*ridge['tests'],*tcn['tests']],scores=combined)
    write(folder/tcn['oof_file'],lambda f:np.savez_compressed(f,keys=KEYS,target_frames=FRAMES,
          smoke=args.smoke,epochs=args.epochs,seed=args.seed,version=result['version'],**poses))
    write_json(folder/'summary.json',result)
    write(folder/'report.md',lambda f:f.write(render(result).encode('utf8')))
    for key,row in combined.items():
        print(key,row['overall'],flush=True)
    print(folder/'report.md',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',default=42,type=int)
    parser.add_argument('--epochs',default=40,type=int)
    parser.add_argument('--no_cond',action='store_true',help='Run only NoCond in a separate result directory.')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if args.device.type not in ('cuda','cpu') or (args.device.type=='cuda' and not torch.cuda.is_available()):
        parser.error('Use an available cuda device or cpu.')
    if args.epochs < 1:
        parser.error('--epochs must be positive.')
    if args.smoke:
        args.epochs = 2
    torch.set_num_threads(2)
    run(args)


if __name__ == '__main__':
    main()
