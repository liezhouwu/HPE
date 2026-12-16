"""Audit the files of a finished P3 64-shot matrix (no model inference)."""
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from run_p3_64shot_matrix import EVALUATIONS, HERE, RUN, SEEDS

METRICS = ("mpjpe", "pa_mpjpe")
ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def audit_train(seed):
    cfg = json.loads((RUN / f"config_seed_{seed}.json").read_text(encoding="utf-8"))
    assert (cfg["seed"], cfg["source_train_shot"], cfg["max_batches"], cfg["epochs"]) == (seed, "64shot", 0, 30)
    assert (cfg["validation_ratio"], cfg["adapt_epochs"]) == (0.2, 5)
    assert cfg["amp"] is False
    checkpoint_dir = HERE / "checkpoints" / f"seed_{seed}"
    source_path = checkpoint_dir / "best.pt"
    assert Path(cfg["source_checkpoint"]) == Path(cfg["checkpoint"]) == source_path
    manifest = json.loads((HERE / "manifests" / f"source_seed_{seed}.json").read_text(encoding="utf-8"))
    order = np.random.default_rng(seed).permutation(30) + 1
    edges = [i * 297 // 64 for i in range(65)]
    assert manifest["seed"] == seed and manifest["source_train_shot"] == "64shot"
    assert manifest["scenes"] == ["E01", "E02", "E03"] and manifest["actions"] == list(ACTIONS)
    assert manifest["train_frame_indices"] == [(a + b) // 2 for a, b in zip(edges, edges[1:])]
    assert manifest["train_subjects"] == sorted(f"S{i:02d}" for i in order[6:])
    assert manifest["validation_subjects"] == sorted(f"S{i:02d}" for i in order[:6])
    log = rows(checkpoint_dir / "training.csv")
    assert [int(row["epoch"]) for row in log] == list(range(1, 31))
    assert all(math.isfinite(float(row["train_mse"])) for row in log)
    valid = [row for row in log if math.isfinite(float(row["val_mpjpe"]))]
    assert [int(row["epoch"]) for row in valid] == [1, 5, 10, 15, 20, 25, 30]
    assert all(math.isfinite(float(row["val_pa_mpjpe"])) for row in valid)
    best = min(valid, key=lambda row: float(row["val_mpjpe"]))
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    assert source["seed"] == seed and source["source_train_shot"] == "64shot"
    assert source["epoch"] == int(best["epoch"]) and source["val_mpjpe"] == float(best["val_mpjpe"])
    for key in ("train_frame_indices", "train_subjects", "validation_subjects"):
        assert list(source[key]) == manifest[key]
    return source_path, source


def audit_prediction(seed, setting):
    stem = f"{setting}_seed_{seed}"
    raw_setting = "s31_adapt" if setting.startswith("s31_adapt_") else setting
    subjects = tuple(f"S{i:02d}" for i in range(31 if setting == "e04_all" else 32, 41))
    seq = [(sub, action) for sub in subjects for action in ACTIONS]
    with np.load(HERE / "results" / f"{stem}.npz", allow_pickle=False) as archive:
        prediction = archive["predictions"]
        assert prediction.shape == (len(seq), 297, 17, 3) and np.isfinite(prediction).all()
        assert json.loads(archive["metadata"].item()) == [
            dict(setting=raw_setting, scene="E04", subject=sub, action=action) for sub, action in seq
        ]
    table = rows(HERE / "results" / f"{stem}.csv")
    assert [(r["row_type"], r["subject"], r["action"], int(r["n_frames"])) for r in table] == (
        [("sequence", sub, action, 297) for sub, action in seq]
        + [("subject", sub, "ALL", 27 * 297) for sub in subjects]
        + [("overall", "ALL", "ALL", len(seq) * 297)]
    )
    for row in table:
        assert (row["scene"], row["unit"], row["setting"]) == ("E04", "mm", raw_setting)
        assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in METRICS)
    for row in table[len(seq):]:
        group = [r for r in table[:len(seq)]
                 if row["row_type"] == "overall" or r["subject"] == row["subject"]]
        assert group and all(math.isclose(float(row[k]), sum(float(r[k]) for r in group) / len(group), rel_tol=1e-12)
                             for k in METRICS)
    return dict(seed=str(seed), setting=setting, **{k: table[-1][k] for k in (*METRICS, "unit", "n_frames")})


def audit_seed(seed):
    expected_stages, summary = [], []
    source_path, source = audit_train(seed)
    expected_stages.append(f"seed_{seed}_train")
    for setting in EVALUATIONS:
        checkpoint = source_path
        if setting.startswith("s31_adapt_"):
            shot = setting.removeprefix("s31_adapt_")
            fit = f"seed_{seed}_fit_{setting}"
            expected_stages.append(fit)
            checkpoint = source_path.with_name(f"s31_adapt_{shot}.pt")
            adapt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert (adapt["seed"], adapt["adapt_subject"], adapt["adapt_shot"]) == (seed, "S31", shot)
            assert Path(adapt["source_checkpoint"]) == source_path and tuple(adapt["adapt_actions"]) == ACTIONS
            assert not torch.equal(source["state_dict"]["regression.fc3.weight"],
                                   adapt["state_dict"]["regression.fc3.weight"])
            fit_log = (RUN / f"{fit}.log").read_text(encoding="utf-8")
            assert f"--adapt-s31 --adapt-shot {shot}" in fit_log
        stage = f"seed_{seed}_eval_{setting}"
        expected_stages.append(stage)
        eval_log = (RUN / f"{stage}.log").read_text(encoding="utf-8")
        command = eval_log.splitlines()[0]
        assert re.search(r'--checkpoint "?' + re.escape(str(checkpoint)) + r'"?$', command)
        summary.append(audit_prediction(seed, setting))
        print(f"verified: seed={seed} {setting}", flush=True)
    return expected_stages, summary


def main():
    state = json.loads((RUN / "status.json").read_text(encoding="utf-8"))
    assert (state["stage"], state["outcome"]) == ("matrix", "completed"), state
    expected_stages, summary = [], []
    for seed in SEEDS:
        stages, results = audit_seed(seed)
        expected_stages.extend(stages)
        summary.extend(results)
    assert expected_stages == state["completed"]
    assert summary == rows(RUN / "summary.csv")
    print("verified: all 3 source trainings, 6 S31 adaptations and 12 evaluation archives/CSVs")


if __name__ == "__main__":
    main()
