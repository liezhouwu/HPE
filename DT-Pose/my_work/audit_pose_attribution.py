"""Audit the MM-Fi P3 attribution snapshots, common recipes, and archived E04 scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import reproduce_dt_pose as dt
from summarize_pose_attribution import load_predictions


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(archive, expected, truth):
    prediction = load_predictions(archive, expected)
    with archive.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    saved = {(row["row_type"], row["scene"], row["subject"], row["action"]): row for row in rows}
    expected_keys = {("sequence", *seq) for seq in expected}
    expected_keys |= {("subject", "E04", person, "ALL") for _, person, _ in expected}
    expected_keys.add(("overall", "E04", "ALL", "ALL"))
    checked(len(rows) == len(saved) and saved.keys() == expected_keys, f"Wrong CSV rows: {archive}")

    def verify_row(key, count, metrics):
        row = saved[key]
        checked(row["unit"] == "mm" and row["setting"] == "e04_all" and int(row["n_frames"]) == count,
                f"Wrong scoring protocol {key}: {archive}")
        np.testing.assert_allclose([float(row["mpjpe"]), float(row["pa_mpjpe"])], metrics, rtol=0, atol=1e-6,
                                   err_msg=f"Wrong archived metrics {key}: {archive}")

    metrics = []
    for seq, pred, gt in zip(expected, prediction, truth, strict=True):
        scores = dt.evaluate_predictions_mm(pred, gt)
        verify_row(("sequence", *seq), 297, scores)
        metrics.append(scores)
    metrics = np.array(metrics)
    people = np.array([seq[1] for seq in expected])
    for person in set(people):
        mask = people == person
        verify_row(("subject", "E04", person, "ALL"), 297 * int(mask.sum()), metrics[mask].mean(axis=0))
    overall = metrics.mean(axis=0)
    verify_row(("overall", "E04", "ALL", "ALL"), 297 * len(expected), overall)
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="audit finished pose runs while pretraining continues")
    args = parser.parse_args()
    work = dt.HERE
    location = work / "attribution"
    cfg = json.loads((work / "config.json").read_text(encoding="utf-8-sig"))
    dataset = work / cfg["dataset_root"]
    subdir = Path("checkpoints/seed_42/full")
    split_path = Path("manifests/full/source_seed_42.json")
    old_pretrain = work / subdir / "pretrain/last.pt"
    old = dt.load_checkpoint(old_pretrain)
    checked(old["phase"] == "pretrain" and old["epoch"] == old["recipe"]["pretrain_epochs"] == 50,
            "Baseline pretraining checkpoint is not epoch 50")
    expected = [("E04", f"S{i:02d}", f"A{j:02d}") for i in range(31, 41) for j in range(1, 28)]
    truth = [np.load(dataset.joinpath(*seq, "ground_truth.npy"), allow_pickle=False) for seq in expected]
    ref_manifest = json.loads((work / split_path).read_text(encoding="utf-8-sig"))
    train, val = dt.source_split(42, 0.2)
    checked(ref_manifest["train_subjects"] == list(train) and ref_manifest["validation_subjects"] == list(val)
            and ref_manifest["scenes"] == ["E01", "E02", "E03"]
            and ref_manifest["actions"] == list(dt.ALL_ACTIONS)
            and ref_manifest["train_frame_indices"] == list(range(297)), "Baseline training manifest mismatch")

    runs = [(work, (30,), False, False, 50),
            (location / "global_24_pose50", (30, 50), True, False, 50),
            (location / "global_30_pose50", (30, 40, 50), True, True, 50),
            (location / "global_24_pretrain100", (30, 50), True, False, 100)]
    ref_pose = dt.load_checkpoint(runs[1][0] / subdir / "epoch_050.pt")["recipe"]
    for run, epochs, shuffle, full, pretrain_epoch in runs:
        checkpoint_dir = run / subdir
        if pretrain_epoch == 100 and args.available:
            status = checkpoint_dir / "training_time.json"
            if not status.is_file() or json.loads(status.read_text())["status"] != "completed":
                print("PENDING: global_24_pretrain100 pose training; not audited")
                continue
        manifest = json.loads((run / split_path).read_text(encoding="utf-8-sig"))
        expected_manifest = (ref_manifest | {"train_subjects": sorted((*train, *val)), "validation_subjects": []}
                             if full else ref_manifest)
        checked(manifest == expected_manifest, f"Source manifest mismatch: {run}")
        parent_path = old_pretrain if pretrain_epoch == 50 else checkpoint_dir / "pretrain/last.pt"
        parent = old if pretrain_epoch == 50 else dt.load_checkpoint(parent_path)
        checked(parent["phase"] == "pretrain" and parent["epoch"] == pretrain_epoch
                and parent["recipe"] == old["recipe"] | {"pretrain_epochs": pretrain_epoch},
                f"Pretraining recipe mismatch: {parent_path}")
        encoder = {k.removeprefix("encoder."): v for k, v in parent["state_dict"].items() if k.startswith("encoder.")}
        checked(len(encoder) == 50, f"Unexpected encoder state: {parent_path}")
        for epoch in epochs:
            weights = checkpoint_dir / (f"epoch_{epoch:03d}.pt" if shuffle else "best.pt")
            pose = dt.load_checkpoint(weights)
            recipe = dict(ref_pose)
            if not shuffle:
                del recipe["global_pose_shuffle"]
                recipe["epochs"] = 30
            if full:
                recipe["all_source_subjects"] = True
            checked(pose["phase"] == "train" and pose["epoch"] == epoch and pose["recipe"] == recipe,
                    f"Pose checkpoint recipe mismatch: {weights}")
            checked(Path(pose["parent"]["path"]).resolve() == parent_path.resolve()
                    and pose["parent"]["epoch"] == pretrain_epoch
                    and all(torch.equal(pose["state_dict"][k], v) for k, v in encoder.items()),
                    f"Frozen encoder mismatch: {weights}")
            suffix = f"_epoch_{epoch:03d}" if shuffle else ""
            archive = run / "results/full" / f"e04_all{suffix}_seed_42.npz"
            mpjpe, pa = verify_archive(archive, expected, truth)
            print(f"{run.name} epoch {epoch}: {len(encoder)} frozen tensors and 80,190 E04 frames verified; "
                  f"MPJPE {mpjpe:.4f} mm, PA-MPJPE {pa:.4f} mm", flush=True)


if __name__ == "__main__":
    main()
