"""Compare the local and official MM-Fi pretraining loss and gradients on real CSI."""
import ast
import importlib.util
import json
import sys
from argparse import Namespace

import numpy as np
import torch
from torch.nn import functional as F

import reproduce_dt_pose as dt


def main():
    official = dt.HERE.parent / "official_code"
    sys.path.insert(0, str(official))
    spec = importlib.util.spec_from_file_location("official_dt_model", official / "model/model.py")
    official_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official_model)
    utils = official / "utils.py"
    losses = [node for node in ast.parse(utils.read_text(encoding="utf-8")).body
              if isinstance(node, ast.FunctionDef) and node.name in ("uniformity_loss", "infonce_loss")]
    reference = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=losses, type_ignores=[]), str(utils), "exec"), reference)

    args = Namespace(**json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig")))
    args.work, args.smoke_limit = dt.HERE, 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((dt.HERE / getattr(args, key)).resolve()))
    torch.set_num_threads(2)
    subjects = dt.source_manifest(args)["train_subjects"]
    frames = dt.DTPoseFrames(args, dt.SOURCE_SCENES, subjects, mode="pairs")
    batch = torch.utils.data.default_collate([frames[i] for i in (0, 22, 59, 296, 320, 391, 592, 900)])
    weights = dt.require_checkpoint(dt.checkpoint_root(args) / "pretrain/last.pt", args, "pretrain")["state_dict"]
    local = dt.pretrain_model(args).train()
    original = official_model.MAE_ViT(image_size=(114, 10), patch_size=(2, 2), encoder_layer=4,
                                      encoder_head=4, decoder_layer=2, decoder_head=4, emb_dim=256,
                                      mask_ratio=args.mask_ratio).train()
    local.load_state_dict(weights)
    original.load_state_dict(weights)

    np.random.seed(42)
    local_loss = dt.pretrain_loss(local, batch, lambda tensor: tensor, args, 1)[0]
    local_loss.backward()
    np.random.seed(42)
    current = batch["csi"]
    n = len(current)
    recon, mask, features, projected = original(torch.cat((current, batch["next_csi"])), "train")
    original_loss = (((recon[:n] - current).square() * mask[:n]).mean() / args.mask_ratio
                     + 0.01 * reference["uniformity_loss"](features[:n])
                     + 0.0001 * reference["infonce_loss"](projected, temperature=0.5))
    original_loss.backward()

    parameters = list(zip(local.named_parameters(), original.named_parameters(), strict=True))
    differences = []
    for (name, param), (original_name, original_param) in parameters:
        if name != original_name:
            raise ValueError(f"Parameter names differ: {name}, {original_name}")
        torch.testing.assert_close(param.grad, original_param.grad, atol=1e-7, rtol=0)
        differences.append(float((param.grad - original_param.grad).abs().max()))
    torch.testing.assert_close(local_loss, original_loss, atol=1e-7, rtol=0)
    print(f"local_loss={float(local_loss.detach()):.12f} official_loss={float(original_loss.detach()):.12f}")
    print(f"parameter_tensors={len(parameters)} max_abs_gradient_difference={max(differences):.9g}")


if __name__ == "__main__":
    main()
