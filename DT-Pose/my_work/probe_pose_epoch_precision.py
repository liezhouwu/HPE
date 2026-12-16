"""Fork the source-selected baseline for one matched AMP/FP32 pose epoch."""
import argparse
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import reproduce_dt_pose as dt
from summarize_pose_attribution import measure


def batch_order_hash(loader, epoch, count):
    loader.batch_sampler.epoch = epoch - 1
    digest = hashlib.sha256()
    for batch in islice(loader.batch_sampler, count):
        digest.update(np.asarray([len(batch), *batch], dtype="<i8").tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="try 4 batches on each arm without writing results")
    cli = parser.parse_args()
    start = dt.HERE / "checkpoints/seed_42/full/last.pt"
    prior = dt.load_checkpoint(start)
    config = json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig"))
    recipe = prior["recipe"]
    args = argparse.Namespace(**(config | recipe))
    if (prior["phase"], prior["epoch"], prior["best_epoch"], args.seed, args.source_train_shot) != (
            "train", 30, 30, 42, "full") or prior["scheduler"] is not None or recipe.get("global_pose_shuffle"):
        raise ValueError("requires the source-only selected, sequence-batched baseline at epoch 30")
    args.smoke_batches = 4 if cli.smoke else 0
    epoch = prior["epoch"] + 1
    directory = dt.HERE / "attribution/pose_precision_epoch31"
    dt.seed_everything(args.seed, args.cudnn_benchmark)
    manifest = dt.source_manifest(args)
    train = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["train_subjects"], shot=args.source_train_shot)
    val = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["validation_subjects"])
    source_loader = dt.make_loader(args, val)
    frozen = {key for key, param in dt.pose_model().named_parameters() if not param.requires_grad}
    with start.open("rb") as stream:
        start_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    probe = dict(start_path=str(start), start_sha256=start_sha, epoch=epoch, manifest=manifest,
                 train_frames=len(train), source_validation_frames=len(val), amp_initial_scaler=prior["scaler"])
    rows = []
    expected = [("E04", f"S{s:02d}", f"A{a:02d}") for s in range(31, 41) for a in range(1, 28)]
    if not cli.smoke:
        dataset = Path(args.dataset_root)
        gt = np.stack([np.load(dataset.joinpath(*key, "ground_truth.npy"), allow_pickle=False)
                       for key in expected]).astype(np.float64) * 1000
    for label, amp in (("amp", True), ("fp32", False)):
        args.work, args.eval_epoch = directory / label, epoch
        loader = dt.make_loader(args, train, train=True)
        batches = args.smoke_batches or len(loader)
        sampler_hash = batch_order_hash(loader, epoch, batches)
        if label == "amp":
            probe.update(batches=batches, batch_order_sha256=sampler_hash)
        elif probe["batch_order_sha256"] != sampler_hash:
            raise ValueError("precision arms would see different source batches")
        branch_recipe = recipe | {"amp": amp, "epochs": epoch}
        output = dt.checkpoint_root(args) / f"epoch_{epoch:03d}.pt"
        if not cli.smoke and output.is_file():
            ckpt = dt.require_checkpoint(output, args, "train")
            if (ckpt["recipe"], ckpt["precision_probe"]) != (branch_recipe, probe):
                raise ValueError(f"existing checkpoint does not match probe: {output}")
            stats = ckpt["statistics"]
        else:
            model = dt.pose_model().to(args.device)
            model.load_state_dict(prior["state_dict"])
            optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                        lr=args.lr, weight_decay=args.pose_weight_decay)
            optimizer.load_state_dict(prior["optimizer"])
            scaler = torch.amp.GradScaler("cuda") if amp else None
            if scaler is not None:
                scaler.load_state_dict(prior["scaler"])
            dt.restore_rng(prior["rng"])
            begin = perf_counter()
            print(f"{label} starting epoch={epoch} batches={batches} order={sampler_hash}", flush=True)
            mse, loss, _ = dt.run_epoch(model, loader, args, epoch, "train", f"{label} epoch={epoch}", optimizer, scaler)
            train_sec = perf_counter() - begin
            _, _, (source, pa) = dt.run_epoch(model, source_loader, args, epoch, "val", label)
            stats = dict(train_mse=mse, train_mpjpe_mm=1000 * loss, train_seconds=train_sec,
                         source_mpjpe_mm=source, source_pa_mpjpe_mm=pa)
            weights = {key: tensor.cpu() for key, tensor in model.state_dict().items()}
            ckpt = dict(state_dict=weights, phase="train", epoch=epoch, parent=prior["parent"],
                        recipe=branch_recipe, precision_probe=probe, statistics=stats)
            del model, optimizer
        if not frozen or not all(torch.equal(prior["state_dict"][key], ckpt["state_dict"][key]) for key in frozen):
            raise ValueError(f"{label} changed the frozen encoder")
        print(f"{label} source FP32 metrics: {stats}; frozen tensors={len(frozen)}", flush=True)
        if cli.smoke:
            continue
        if not output.is_file():
            output.parent.mkdir(parents=True, exist_ok=True)
            dt.atomic_save(output, ckpt, checkpoint=True)
        result = args.work / "results/full" / f"e04_all_epoch_{epoch:03d}_seed_{args.seed}.npz"
        if not (result.is_file() and result.with_suffix(".csv").is_file()):
            dt.predict_target(args, "e04_all")
        scores, *_ = measure(result, expected, gt)
        rows.append(dict(precision=label, epoch=epoch, **stats, e04_mpjpe_mm=scores[0], e04_pa_mpjpe_mm=scores[1],
                         e04_root_error_mm=scores[2], e04_root_x_bias_mm=scores[3]))
        print(rows[-1], flush=True)
    if rows:
        for key in ("source_mpjpe_mm", "source_pa_mpjpe_mm", "e04_mpjpe_mm", "e04_pa_mpjpe_mm"):
            print(f"FP32 - AMP {key}: {rows[1][key] - rows[0][key]:+.2f}", flush=True)
        with (directory / "pose_precision_epoch31.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
