"""Recipe shared by timing, smoke and formal jobs."""
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from models import make_model
from protocol import LABEL, ROOM_ID, OUT

GRID = ((.001, .2), (.01, .2), (.01, .4), (.05, .4))
SEEDS = (42, 43, 44)
EPOCHS, BATCH = 80, 32
VERSION = 'step20c1-v1'


def prepare_output(directory):
    if not directory.is_relative_to(OUT) or directory.resolve() != directory:
        raise ValueError(f'Unsafe output directory: {directory}')
    directory.mkdir(parents=True, exist_ok=True)


def atomic(path, write):
    prepare_output(path.parent)
    tmp = path.with_name(path.name + '.tmp')
    if path.resolve() != path or tmp.resolve() != tmp:
        raise ValueError(f'Redirected output: {path}')
    with tmp.open('wb') as f:
        write(f)
    tmp.replace(path)


def augment(x, rng):
    b, channels, f, t = x.shape
    device = x.device
    def uniform(shape):
        return torch.rand(shape, device=device, generator=rng)
    def band(n, cap):
        width = torch.randint(1, cap+1, (b, 1), device=device, generator=rng)
        start = (uniform((b, 1))*(n-width+1)).long()
        positions = torch.arange(n, device=device)[None, :]
        return (positions >= start) & (positions < start+width)
    mask = (band(f, 4)[:, None, :, None] | band(t, 8)[:, None, None, :]) & (uniform((b, 1, 1, 1)) < .5)
    scale = torch.randn((b, channels, 1, 1), device=device, generator=rng) * .1
    scale = torch.where(uniform((b, 1, 1, 1)) < .5, scale.exp(), 1.)
    return (x*scale).masked_fill(mask, 0.)


def fit(x, rows, arm, wd, dropout, seed, epochs, device, checkpoint=None, stop_after=None):
    started = perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    model = make_model(arm, dropout).to(device, memory_format=torch.channels_last)
    src = x[rows]
    mean = src.mean((0, 3), dtype=np.float64)[..., None].astype(np.float32)
    std = src.std((0, 3), dtype=np.float64)[..., None].clip(min=1e-6).astype(np.float32)
    xx = torch.as_tensor((src-mean)/std, device=device)
    yy = torch.as_tensor(LABEL[rows], device=device)
    rooms = torch.as_tensor(ROOM_ID[rows], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=wd)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.1)
    recipe = dict(version=VERSION, arm=arm, rows=rows.tolist(), wd=wd, dropout=dropout,
                  seed=seed, epochs=epochs, device=str(device))
    done, elapsed = 0, 0.
    if checkpoint is not None and checkpoint.exists():
        if checkpoint.resolve() != checkpoint:
            raise ValueError(f'Redirected checkpoint: {checkpoint}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['recipe'] != recipe or not 0 <= state['done'] <= epochs:
            raise ValueError(f'Checkpoint recipe mismatch: {checkpoint}')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler']); rng.set_state(state['rng'])
        random.setstate(state['random']); torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        done, elapsed = state['done'], state['elapsed']
        print(f'Resume {checkpoint.stem}: {done}/{epochs}', flush=True)
    model.train()
    last = epochs if stop_after is None else min(epochs, stop_after)
    for ep in range(done+1, last+1):
        losses = []
        for ids in torch.randperm(len(xx), device=device, generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(augment(xx[ids], rng).contiguous(memory_format=torch.channels_last), rooms[ids]), yy[ids])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        loss_value = torch.stack(losses).mean().item()
        if not np.isfinite(loss_value):
            raise FloatingPointError('Nonfinite training loss')
        if ep == last or ep % 10 == 0:
            print(f'{arm} n={len(rows)} wd={wd:g} drop={dropout:g} seed={seed} epoch={ep}/{epochs} loss={loss_value:.6f}', flush=True)
        if checkpoint is not None:
            state = dict(recipe=recipe, done=ep, elapsed=elapsed+perf_counter()-started, model=model.state_dict(),
                         optimizer=opt.state_dict(), scheduler=schedule.state_dict(), rng=rng.get_state(),
                         random=random.getstate(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
            atomic(checkpoint, lambda f: torch.save(state, f))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return (model.eval(), mean, std), elapsed + perf_counter()-started


@torch.inference_mode()
def logits(trained, x):
    model, mean, std = trained
    model.eval()
    xt = torch.as_tensor((x-mean)/std, device=next(model.parameters()).device)
    z = np.concatenate([model(batch.contiguous(memory_format=torch.channels_last)).cpu().numpy()
                        for batch in xt.split(BATCH)]).astype(np.float64)
    if not np.isfinite(z).all():
        raise FloatingPointError('Nonfinite logits')
    return z


def configure(device):
    torch.set_num_threads(1)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available in the selected environment')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


def timing():
    import json
    from protocol import features, fold_indices
    device = torch.device('cuda')
    configure(device)
    x = features(); source = fold_indices('E01')[2]
    folder = OUT / 'timing'; path = folder / 'arm_c_80epoch.json'
    if path.is_file():
        print(path.read_text(encoding='utf-8'), flush=True)
        return
    _, seconds = fit(x, source, 'freqtime_mix', .001, .2, 42, EPOCHS, device,
                     folder / 'arm_c_80epoch.pt')
    result = dict(protocol_version=VERSION, gpu=torch.cuda.get_device_name(device), arm='freqtime_mix',
                  held='E01', recordings=540, epochs=EPOCHS, t_one_seconds=seconds,
                  estimated_seconds=3*3*(4*2*.5+3)*seconds,
                  estimate_formula='3 arms * 3 folds * (8 half-size inner jobs + 3 refits) * t_one')
    message = json.dumps(result, indent=2)
    atomic(path, lambda f: f.write((message+'\n').encode('utf-8')))
    print(message, flush=True)


if __name__ == '__main__':
    timing()
