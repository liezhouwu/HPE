"""Calibrate the short full-network screen with known conditional evidence."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from my_method.FullBackboneControl.screen import TRAIN_FRAMES, base, graph, save
from evaluate.mmfi_evaluation import evaluate_predictions_mm

SEED = 43
HELD = 'E02'
EPOCHS = 3
BATCH = 32
SHIFT = 5
STEP_METERS = .125
LEVELS = (3., 1., 0.)
ARMS = ('shared_add', 'visible_add', 'visible_product', 'hidden_product')


def sign_table(shape, seed, device):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(2 * rng.integers(2, size=(*shape, 3), dtype=np.int8) - 1).to(device).float()


def tone_templates(device):
    rng = np.random.default_rng(327551)
    block = rng.choice([-1., 1.], size=(2, 19))
    tone = np.repeat(block - block.mean(1, keepdims=True), 6, axis=1)
    tone /= np.sqrt(np.square(tone).mean(1, keepdims=True))
    return torch.as_tensor(tone, dtype=torch.float32, device=device)


def project(x, tones):
    spectrum = x[..., (0, 2), :, :].float().mean(-1)
    return (spectrum * tones).mean(-1)


def amplitude_terms(arm, signs, wrong_context=False):
    y, s, hidden = signs.unbind(-1)
    r = y if arm == 'shared_add' else y * (hidden if arm == 'hidden_product' else s)
    c = s.roll(SHIFT, dims=1) if wrong_context else s
    return r, c


def intervene(x, arm, signs, tones, scale, level, wrong_context=False):
    r, c = amplitude_terms(arm, signs, wrong_context)
    perturbed = x.float().clone()
    perturbations = torch.stack((r, c), -1)[..., None, None] * (tones * scale[:, None])[..., None]
    perturbed[..., (0, 2), :, :] += level * perturbations
    return perturbed


class Fusion(nn.Module):
    """Equal parameters, inputs and backbone; change the observation interaction."""

    def __init__(self, device, product, scale):
        super().__init__()
        self.backbone = graph.make_model(device)
        self.response = nn.Linear(114, 1, bias=False, device=device)
        self.context = nn.Linear(114, 1, bias=False, device=device)
        self.register_buffer('scale', scale.detach().clone())
        self.product = product
        self.register_buffer('axis', torch.tensor([1., 0., 0.], device=device))

    def forward(self, amplitude):
        spectra = amplitude[:, (0, 2)].mean(dim=-1)
        spectra = (spectra - spectra.mean(dim=-1, keepdim=True)) / self.scale[:, None]
        a = self.response(spectra[:, 0]).tanh()
        b = self.context(spectra[:, 1]).tanh()
        if self.product:
            g = a * b
        else:
            g = (a + b) / 2
        p = graph.forward(self.backbone, amplitude, amplitude.device,
                          bf16=amplitude.device.type == 'cuda').float()
        return p + STEP_METERS * g[..., None] * self.axis


def label(mean_pose, table):
    offset = table[..., :1, None] * mean_pose.new_tensor([STEP_METERS, 0., 0.])
    return mean_pose + offset


def x_scores(p, labels, center):
    dx = p[..., 0].mean(-1, dtype=np.float64) - center
    target = labels[..., 0].mean(-1, dtype=np.float64) - center
    wrong = np.square(dx-target).mean()
    shape = p - p.mean(-2, keepdims=True)
    geom = shape - shape.mean(1, keepdims=True)
    return dict(skill_pct=float(100*(1-wrong/(STEP_METERS**2))),
                accuracy_pct=float(100*np.mean((dx*target > 0) + .5*(dx == 0))),
                x_rmse_mm=float(1000*np.sqrt(wrong)),
                articulation_false_motion_mm=float(1000*np.sqrt(np.square(geom).sum(-1).mean())))


def summarize(p, y, keys, center, official):
    p, y = p.cpu().numpy(), y.cpu().numpy()
    columns = np.asarray(keys)
    masks = {r: columns[:, 0] == r for r in base.ROOMS if r in columns[:, 0]}
    if HELD in masks:
        masks.update(held=masks[HELD], seen=~masks[HELD])

    def measure(mask):
        row = x_scores(p[mask], y[mask], center)
        if official:
            mp, pa = evaluate_predictions_mm(p[mask].reshape(-1, 17, 3), y[mask].reshape(-1, 17, 3))
            row.update(mpjpe_mm=float(mp), pa_mpjpe_mm=float(pa),
                       root_mm=float(np.linalg.norm(p[mask, :, 0]-y[mask, :, 0], axis=-1).mean()*1000))
        return row

    return {**{name: measure(mask) for name, mask in masks.items()},
            'by_subject': {s: measure(columns[:, 1] == s) for s in sorted(set(columns[:, 1]))}}


@torch.inference_mode()
def evaluate(model, dataset, arm, signs, tone, scale, mean_pose, level, wrong_context=False, oracle=None):
    x, keys = dataset[0], dataset[2]
    center = mean_pose[:, 0].mean().item()
    y = label(mean_pose, signs)
    # Chunk by clip so the context replacement is defined before flattening.
    predictions = []
    if model is not None:
        model.eval()
    for i in range(0, len(x), BATCH // x.shape[1]):
        j = i + BATCH // x.shape[1]
        decoded = intervene(x[i:j], arm, signs[i:j], tone, scale, level, wrong_context)
        if oracle is None:
            prediction = model(decoded.flatten(0, 1)).reshape(-1, x.shape[1], 17, 3)
        else:
            measured = (project(decoded, tone) - oracle) / (scale * level)
            a, b = measured.clamp(-1, 1).unbind(-1)
            estimated = a if arm == 'shared_add' else a * b
            prediction = mean_pose + estimated[..., None, None] * decoded.new_tensor([STEP_METERS, 0., 0.])
        predictions.append(prediction)
    return summarize(torch.cat(predictions), y, keys, center, level == LEVELS[0] and not wrong_context and oracle is None)


def fit_arm(arm, fit, valid, scale, tone, mean, report, output):
    x = fit[0]
    device = x.device
    base.seed_everything(SEED)
    model = Fusion(device, arm.endswith('_product'), scale)
    opt = torch.optim.AdamW(graph.param_groups_simple(model, lr=.0003, wd=.02), lr=.0003)
    rng = torch.Generator(device=device).manual_seed(SEED)
    row = dict(parameters=sum(p.numel() for p in model.parameters()), train_loss_mm=[])
    report['arms'][arm] = row
    print(arm, 'fit frames', x.shape[0]*x.shape[1], 'parameters', row['parameters'], flush=True)
    for ep in range(1, EPOCHS+1):
        model.train()
        signs = sign_table(x.shape[:2], SEED + 30000 + ep, device)
        y = label(mean, signs).flatten(0, 1)
        samples = x.flatten(0, 1)
        signs = signs.flatten(0, 1)
        total = 0.
        for i, ids in enumerate(torch.randperm(len(y), device=device, generator=rng).split(BATCH), 1):
            opt.zero_grad(set_to_none=True)
            prediction = model(intervene(samples[ids], arm, signs[ids], tone, scale, LEVELS[0]))
            loss = (prediction-y[ids]).norm(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach().item()*len(ids)
            if i % 72 == 0:
                print(arm, ep, i, 'train MPJPE', round(1000*total/min(i*BATCH, len(y)), 3), flush=True)
        row['train_loss_mm'].append(1000*total/len(y))
        save(output, report)
    fit_mask = np.unique(np.asarray(fit[2])[:, 1], return_index=True)[1]
    fit_small = (fit[0][fit_mask], None, [fit[2][i] for i in fit_mask])
    row['fit_first_clip_per_person'] = evaluate(model, fit_small, arm, sign_table(fit_small[0].shape[:2], SEED+51, device),
                                             tone, scale, mean, LEVELS[0])
    vs = sign_table(valid[0].shape[:2], SEED+52, device)
    row['valid'] = {}
    for level in LEVELS:
        row['valid'][str(level)] = evaluate(model, valid, arm, vs, tone, scale, mean, level)
        print(arm, 'valid', level, row['valid'][str(level)]['held'], flush=True)
        save(output, report)
    row['wrong_condition'] = evaluate(model, valid, arm, vs, tone, scale, mean, LEVELS[0], True)
    print(arm, 'valid wrong condition', row['wrong_condition']['held'], flush=True)
    save(output, report)


def acceptance(report):
    def primary(arm):
        return report['arms'][arm]['valid']['3.0']
    def recovered(arm):
        h = primary(arm)
        return (h['held']['skill_pct'] >= 50 and
                sum(v['skill_pct'] > 0 for s, v in h['by_subject'].items() if s in report['split']['held']) >= 8)
    add = primary('visible_add')['held']['skill_pct']
    prod = primary('visible_product')['held']['skill_pct']
    wrong = report['arms']['visible_product']['wrong_condition']['held']['skill_pct']
    return dict(shared=recovered('shared_add'), visible_add=recovered('visible_add'),
                visible_product=recovered('visible_product'),
                hidden_negative=primary('hidden_product')['held']['skill_pct'] <= 5,
                condition_gap_pp=prod-wrong, explicit_gain_pp=prod-add)


def check():
    # Over a balanced fixed background, only the product recovers the label in
    # the visible arm; neither visible marginal gives the label on its own.
    s = torch.cartesian_prod(*[torch.tensor([-1., 1.]) for _ in range(3)]).reshape(1, 8, 3)
    x = torch.rand(1, 8, 3, 114, 10).to(torch.float16)
    tone = tone_templates(x.device)
    scale = torch.tensor([.04, .02])
    for arm in ARMS:
        encoded = intervene(x, arm, s, tone, scale, 3)
        wrong = intervene(x, arm, s, tone, scale, 3, True)
        torch.testing.assert_close(encoded[..., :2, :, :], wrong[..., :2, :, :])
        torch.testing.assert_close(encoded[..., 1, :, :], x.float()[..., 1, :, :])
        observed = (project(encoded, tone) - project(x, tone)) / (3*scale)
        recovered = observed.prod(-1)
        y = s[..., 0]
        if arm.startswith('visible'):
            torch.testing.assert_close(recovered, y, atol=2e-6, rtol=0.)
            assert (observed[..., 0]*y).mean().abs().item() < 2e-6
            assert (observed[..., 1]*y).mean().abs().item() < 2e-6
        elif arm == 'hidden_product':
            assert (recovered*y).mean().abs().item() < 2e-6
        else:
            torch.testing.assert_close(observed[..., 0], y, atol=2e-6, rtol=0.)
    print('independence and intervention checks passed', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--cache-root', type=Path, default=ROOT/'csi_cache')
    p.add_argument('--dataset-root', type=Path, default=ROOT.parents[1]/'my_dataset')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    check()
    if args.check_only:
        return
    if args.out is None or args.out.exists():
        p.error('specify a new --out path')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    fold = base.split_fold(SEED, HELD)
    train, val = base.source_split(SEED)
    fold['held'] = tuple(sorted(s for s in (*train, *val) if base.room_of(s) == HELD))
    fit = base.load_split(args, fold['fit'], TRAIN_FRAMES)
    valid = base.load_split(args, fold['select'] + fold['held'], TRAIN_FRAMES)
    tone = tone_templates(fit[0].device)
    measured = project(fit[0], tone)
    scale = (measured - measured.mean(1, keepdims=True)).square().mean((0, 1)).sqrt()
    if not (scale > 0).all():
        raise ValueError('nonfinite or nonvarying reference carrier')
    mean = fit[1].mean((0, 1))
    report = dict(seed=SEED, held=HELD, split=fold, batches=BATCH, epochs=EPOCHS, frames=TRAIN_FRAMES.tolist(),
                  scale_fit=scale.tolist(), fit_mean=mean.tolist(), complete=False, arms={}, oracle={})
    print('fit scales', scale.tolist(), flush=True)
    vs = sign_table(valid[0].shape[:2], SEED+52, fit[0].device)
    for arm in ('shared_add', 'visible_product', 'hidden_product'):
        report['oracle'][arm] = {}
        for level in LEVELS[:2]:
            o = evaluate(None, valid, arm, vs, tone, scale, mean, level, oracle=measured.mean((0, 1)))
            report['oracle'][arm][str(level)] = o
            print('oracle', arm, level, o['held'], flush=True)
    save(args.out, report)
    for arm in ARMS:
        fit_arm(arm, fit, valid, scale, tone, mean, report, args.out)
    report['acceptance'] = acceptance(report)
    report['complete'] = True
    save(args.out, report)
    print(report['acceptance'], flush=True)


if __name__ == '__main__':
    main()
