"""Measure the official contrastive ramp on the same frozen checkpoint and source batch."""
import hashlib
import json
import math

import numpy as np
import torch

import run_official_p3 as runner
from probe_official_pose_trajectory import RUN, load_args


def vector(loss, params, *, retain):
    grads = torch.autograd.grad(loss, params, retain_graph=retain)
    out = torch.cat([g.flatten() for g in grads]).double()
    assert torch.isfinite(out).all()
    return out


def measure(data, model, params, ref, ids, mask_seed, mask_ratio):
    x, y = torch.utils.data.default_collate([data[i] for i in ids])
    np.random.seed(mask_seed)
    recon, mask, features, projected = model(torch.cat((x, y)), "train")
    n = len(ids)
    rec = ((recon[:n] - x).square() * mask[:n]).mean() / mask_ratio
    uniform = ref.uniformity_loss(features[:n])
    contrast = ref.infonce_loss(projected, 0.5)
    rec_grad = vector(rec, params, retain=True)
    uniform_grad = vector(0.01 * uniform, params, retain=True)
    cl_grad = vector(contrast, params, retain=False)
    base_grad = rec_grad + uniform_grad
    weights = [0.0001 + (0.01 - 0.0001) * (epoch - 1) / 400 for epoch in (100, 400)]
    local, long = [base_grad + w * cl_grad for w in weights]
    values = dict(batch_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(), mask_seed=mask_seed,
                  raw_reconstruction_loss=rec.item(), raw_uniformity_loss=uniform.item(),
                  raw_infonce_loss=contrast.item(), base_grad_l2=base_grad.norm().item(),
                  recon_grad_l2=rec_grad.norm().item(), weighted_uniform_grad_l2=uniform_grad.norm().item(),
                  weighted_infonce_epoch100_grad_l2=weights[0] * cl_grad.norm().item(),
                  weighted_infonce_epoch400_grad_l2=weights[1] * cl_grad.norm().item(),
                  changed_total_relative_grad_l2=((long - local).norm() / local.norm()).item(),
                  total_grad_cosine=torch.dot(local, long).item() / (local.norm() * long.norm()).item())
    assert all(math.isfinite(v) for v in values.values() if not isinstance(v, str))
    return values


def main():
    torch.set_num_threads(2)
    args = load_args()
    path = RUN / "checkpoints/seed_42/full/pretrain/last.pt"
    state = runner.dt.load_checkpoint(path)
    assert state["epoch"] == 100 and state["recipe"]["pretrain_autocast_dtype"] == "float16"
    assert args.pretrain_micro_batch == 256 and args.mask_ratio == 0.8
    model = runner.dt.pretrain_model(args).train()
    model.load_state_dict(state["state_dict"])
    del state
    ref = runner.load_reference("official_dt_pose_pretrain_loss", "utils.py")
    data = runner.SourceFrames(args.dataset_root, pairs=True, use_cache=True)
    assert len(data) == 239760
    # Keep the activation footprint small while the GPU diagnostics are running.
    # The number of InfoNCE negatives here is 63, not the official micro-batch's 255.
    batch_size = 64
    perm = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
    ids = perm[:3 * batch_size].reshape(3, batch_size).tolist()
    rows = []
    for i, batch in enumerate(ids):
        result = measure(data, model, tuple(model.encoder.parameters()), ref, batch, 42+i, args.mask_ratio)
        rows.append(result)
        print(f"RAMP_GRAD batch={i+1} base={result['base_grad_l2']:.6g} "
              f"infonce100={result['weighted_infonce_epoch100_grad_l2']:.6g} "
              f"infonce400={result['weighted_infonce_epoch400_grad_l2']:.6g} "
              f"delta_l2_ratio={result['changed_total_relative_grad_l2']:.6f} "
              f"cosine={result['total_grad_cosine']:.6f}", flush=True)
    output = runner.HERE / "attribution/official_p3_pretrain_contrast_ramp.json"
    output.write_text(json.dumps(dict(checkpoint=str(path), n_source_pairs_per_batch=batch_size,
                                      counterfactual=True, device="cpu", rows=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
