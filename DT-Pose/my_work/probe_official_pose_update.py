"""Compare one frozen-encoder pose update on real source frames, without saving weights."""
import importlib.util
import json
import sys
from argparse import Namespace

import torch

import reproduce_dt_pose as dt


def main():
    args = Namespace(**json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig")))
    args.work, args.smoke_limit = dt.HERE, 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((dt.HERE / getattr(args, key)).resolve()))
    device = torch.device(args.device)
    official = dt.HERE.parent / "official_code"
    sys.path.insert(0, str(official))
    path = official / "model/model.py"
    spec = importlib.util.spec_from_file_location("official_dt_pose", path)
    original = importlib.util.module_from_spec(spec)
    # The published line references an undefined local variable; repair in memory only.
    text = path.read_text(encoding="utf-8")
    assert text.count("self.adj_matrix.to(feature.device)") == 1
    exec(compile(text.replace("self.adj_matrix.to(feature.device)", "self.adj_matrix.to(x.device)"),
                 str(path), "exec"), original.__dict__)
    subjects = dt.source_manifest(args)["train_subjects"]
    dataset = dt.DTPoseFrames(args, dt.SOURCE_SCENES, subjects, mode="pose")
    batch = torch.utils.data.default_collate([dataset[297 * s + t] for s in range(0, 648, 81)
                                             for t in (12, 71, 147, 228)])
    csi, gt = batch["csi"].to(device), batch["pose"].to(device)
    local = dt.pose_model()
    reference = original.ViT_Pose_Decoder(original.MAE_Encoder(num_layer=4), keypoints=17, coor_num=3,
                                         token_num=114, dataset="mmfi-csi")
    run = dt.HERE / "attribution/global_24_pose50/checkpoints/seed_42/full"
    for epoch in (1, 30):
        weights = dt.load_checkpoint(run / f"epoch_{epoch:03d}.pt")["state_dict"]
        trained = [name for name, p in local.named_parameters() if p.requires_grad]
        assert trained == [name for name, p in reference.named_parameters() if p.requires_grad]
        losses, deltas = [], []
        for model, scale in ((reference, None), (local, None), (local, 65536.0), (local, 8192.0)):
            model.load_state_dict(weights)
            model.to(device).train()
            params = dict(model.named_parameters())
            optimizer = torch.optim.SGD([params[name] for name in trained], lr=args.lr,
                                        weight_decay=args.pose_weight_decay)
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(args.seed)
            scaler = torch.amp.GradScaler(device.type, init_scale=scale) if scale is not None else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler is not None):
                pred, _ = model(csi)
                loss = (pred.float() - gt).norm(dim=-1).mean()
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            losses.append(float(loss.detach()))
            deltas.append(torch.cat([(params[name].detach().cpu() - weights[name]).flatten()
                                     for name in trained]))
        torch.testing.assert_close(deltas[0], deltas[1], atol=1e-7, rtol=0)
        print(f"epoch={epoch} tensors={len(trained)} official/local FP32 loss={losses[0]:.9f}/{losses[1]:.9f} "
              f"step_max_abs={(deltas[0] - deltas[1]).abs().max():.9g}")
        for initial_scale, loss, delta in zip((65536, 8192), losses[2:], deltas[2:], strict=True):
            skipped = delta.norm().item() == 0
            relative = (deltas[1] - delta).norm() / deltas[1].norm()
            print(f"  AMP scale={initial_scale} loss={loss:.9f} skipped={skipped} relative_step_diff={relative:.6g}")


if __name__ == "__main__":
    main()
