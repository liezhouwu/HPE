"""Train the corrected P3 recipe and report both checkpoint-selection protocols."""
from argparse import ArgumentParser, Namespace
import csv
import json
import msvcrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import run_official_p3 as official
from probe_official_pose_trajectory import group_e04_head_batches, head, write_score_table


dt = official.dt
OUT = official.HERE / "official_p3_multiseed_exhaust"
SELECTIONS = ("source_selected", "e04_selected")


def arguments(seed, shot, work, smoke):
    def read(name):
        return json.loads((official.HERE / name).read_text(encoding="utf-8-sig"))

    profile = read("official_p3.json")
    # Retain the official seed-42 baseline's sampler seed of 0, but vary it across repeats.
    init_seed = profile["init_rand_seed"] + seed - profile["seed"]
    profile.update(seed=seed, init_rand_seed=init_seed, epoch_iterator="exhaust",
                   cuda_matmul_precision="tf32", pretrain_autocast_dtype="float16", pose_candidates="every_epoch")
    if smoke:
        profile.update(pretrain_epochs=2, warmup_epochs=1, epochs=2,
                       pretrain_micro_batch=2, pretrain_batch_size=4)
    args = Namespace(**(read("config.json") | profile))
    args.official_config = profile
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((official.HERE / getattr(args, key)).resolve()))
    args.work, args.adapt_shot = work, shot
    args.device, args.source_train_shot, args.source_cache = "cuda", "full", True
    args.amp = args.cudnn_benchmark = False
    args.smoke_limit = args.smoke_batches = int(smoke)
    args.keep_pose_epochs = range(1, args.epochs + 1)
    args.stop_after_epoch = None
    return args


@torch.inference_mode()
def select_checkpoints(args, final):
    model = dt.pose_model().to(args.device).eval()
    model.load_state_dict(final["state_dict"])
    # pose heads share the same frozen encoder; compute each ranking split's features once.
    def rank(selection, features, truth):
        scores = []
        root = dt.checkpoint_root(args)
        for epoch in args.keep_pose_epochs:
            path = root / f"epoch_{epoch:03d}.pt"
            checkpoint = dt.require_checkpoint(path, args, "train")
            if checkpoint["epoch"] != epoch or checkpoint["recipe"] != final["recipe"]:
                raise ValueError(f"Mismatched pose candidate: {path}")
            model.load_state_dict(checkpoint["state_dict"])
            pred = torch.cat([head(model, x) for x in features]).cpu().numpy()
            if pred.shape != truth.shape:
                raise ValueError(f"Incomplete selection predictions for {selection}: {pred.shape} != {truth.shape}")
            # Same float64 unaligned mean joint distance as the shared evaluator.
            mpjpe = float(np.linalg.norm(pred.astype(np.float64) - truth, axis=-1).mean() * 1000)
            if not np.isfinite(mpjpe):
                raise ValueError(f"Non-finite selection MPJPE: {path}")
            scores.append((epoch, mpjpe))
            print(f"seed={args.seed} epoch={epoch}/{args.epochs} phase={selection} mpjpe={mpjpe:.6f}", flush=True)
        write_score_table(args.work / f"ranking_{selection}_seed_{args.seed}.csv", ("epoch", "mpjpe_mm"), scores)
        epoch, mpjpe = min(scores, key=lambda row: (row[1], row[0]))
        diagnostic = selection == "e04_selected"
        provenance = dict(selection=selection, diagnostic_only=diagnostic, epoch=epoch,
                          metric="mpjpe_mm", selection_mpjpe_mm=mpjpe, selection_frames=len(truth),
                          selection_data="E04 S31-S40, all frames" if diagnostic else "E01-E03, frame 297 only")
        branch = Namespace(**(vars(args) | {"work": args.work / selection, "selection_tag": selection}))
        selected = dt.checkpoint_root(branch) / "best.pt"
        selected.parent.mkdir(parents=True, exist_ok=True)
        chosen = dt.load_checkpoint(root / f"epoch_{epoch:03d}.pt")
        if selected.is_file():
            saved = dt.load_checkpoint(selected)
            if (saved["epoch"], saved["recipe"]) != (epoch, chosen["recipe"]):
                raise ValueError(f"Existing selection differs; refusing to mix adaptation parents: {selected}")
        dt.atomic_save(selected, chosen | {"model_selection": provenance}, checkpoint=True)
        dt.atomic_save(selected.with_name(f"selection_{selection}_seed_{args.seed}.json"), provenance)
        print(f"seed={args.seed} selected={selection} pose_epoch={epoch} MPJPE={mpjpe:.6f}mm", flush=True)
        return branch, provenance

    source = official.SourceFrames(args.dataset_root, pairs=False, use_cache=True)
    source_x = torch.from_numpy(np.stack([dt.csi_frames(p)[official.ANCHORS] for p in source.cached_paths]))
    source_y = np.stack([np.load(p / "ground_truth.npy", allow_pickle=False)[official.ANCHORS] for p in source.paths])
    source_features = [model(x.to(args.device))[1] for x in source_x.split(args.batch_size)]
    # Commit the source-only choice before loading E04 features or labels.
    source_choice = rank("source_selected", source_features, source_y)

    target = dt.DTPoseFrames(args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS, mode="predict")
    features, predictions = [], []
    for batch in dt.make_loader(args, target):
        pred, feature = model(batch["csi"].to(args.device, non_blocking=True))
        features.append(feature)
        predictions.append(pred.cpu().numpy())
    truth = np.concatenate([np.load(s[3] / "ground_truth.npy", allow_pickle=False) for s in target.sequences])
    features = group_e04_head_batches(model, features, np.concatenate(predictions))
    return source_choice, rank("e04_selected", features, truth)


def run_seed(args):
    args.work.mkdir(parents=True, exist_ok=True)
    summary = args.work / f"summary_seed_{args.seed}_adapt_{args.adapt_shot}.csv"
    with (args.work / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        source = args.work / f"manifests/full/source_seed_{args.seed}.json"
        source.parent.mkdir(parents=True, exist_ok=True)
        dt.atomic_save(source, official.manifest(args) | {"selection": "source_selected_and_e04_selected"})
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        official.fit(args, "pretrain", smoke_batches=args.smoke_batches)
        final = official.fit(args, "train", smoke_batches=args.smoke_batches)
        if summary.is_file():
            print(f"seed={args.seed} already evaluated: {summary}", flush=True)
            return summary
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        choices = select_checkpoints(args, final)
        rows = []
        for branch, selection in choices:
            root = dt.checkpoint_root(branch)
            branch.resume = (root / f"adapt_{branch.adapt_shot}/last.pt").is_file()
            dt.train_stage(branch, "adapt")
            for setting in dt.SETTINGS:
                archive = dt.predict_target(branch, setting)
                with archive.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
                    overall, = (r for r in csv.DictReader(stream) if r["row_type"] == "overall")
                rows.append((args.seed, selection["selection"], selection["diagnostic_only"], selection["epoch"],
                             setting, args.adapt_shot if setting == "s31_adapt" else "",
                             overall["mpjpe"], overall["pa_mpjpe"], overall["n_frames"],
                             archive.with_suffix(".csv").relative_to(args.work).as_posix()))
        write_score_table(summary, ("seed", "selection", "diagnostic_only", "pose_epoch", "setting", "adapt_shot",
                                    "mpjpe_mm", "pa_mpjpe_mm", "n_frames", "metrics_csv"), rows)
    print(f"seed={args.seed} saved selection comparison: {summary}", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=(43, 44))
    parser.add_argument("--adapt-shot", choices=dt.SHOT_FRAME_COUNTS, default="full")
    parser.add_argument("--smoke", action="store_true", help="short end-to-end check in a temporary folder")
    cli = parser.parse_args()
    if len(set(cli.seeds)) != len(cli.seeds):
        parser.error("seeds must be distinct")
    if not torch.cuda.is_available():
        raise RuntimeError("The corrected DT-Pose profile requires CUDA")
    torch.set_num_threads(1)
    if cli.smoke:
        with TemporaryDirectory(prefix=".smoke-multiseed-", dir=official.HERE) as directory:
            for seed in cli.seeds:
                args = arguments(seed, "4shot", Path(directory) / f"seed_{seed}", True)
                args.adapt_epochs = 1
                # Exercise an actual interrupted pretrain; one micro-batch of gradients is pending.
                torch.backends.cuda.matmul.fp32_precision = "tf32"
                prior = official.fit(args, "pretrain", smoke_batches=1, stop=1)
                assert prior["epoch"] == 1 and prior["updates"] == 0 and prior["pending_gradients"]
                del prior
                summary = run_seed(args)
                base = dt.checkpoint_root(args)
                assert dt.load_checkpoint(base / "pretrain/last.pt")["updates"] == 1
                with summary.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert [(r["selection"], r["setting"]) for r in rows] == [
                    (selection, setting) for selection in SELECTIONS for setting in dt.SETTINGS]
                for row in rows:
                    result = args.work / row["metrics_csv"]
                    assert result.with_suffix(".npz").is_file() and row["n_frames"] == "297"
                    assert f'_{row["selection"]}_seed_{seed}' in result.stem
                    with result.open(encoding="utf-8-sig", newline="") as stream:
                        assert [r["row_type"] for r in csv.DictReader(stream)] == ["sequence", "subject", "overall"]
                assert run_seed(args) == summary
        print("DT-Pose multiseed smoke passed", flush=True)
        return
    for seed in cli.seeds:
        run_seed(arguments(seed, cli.adapt_shot, OUT / f"seed_{seed}", False))


if __name__ == "__main__":
    main()
