"""50-epoch pretraining A/B: only change gradient accumulation from 1 to 16."""
import argparse
import csv
import json
import math
import msvcrt
from pathlib import Path
import subprocess
import sys

import torch

import reproduce_dt_pose as dt
from summarize_pose_attribution import archived_overall

HERE = dt.HERE
CONFIG = HERE / "attribution_pretrain_accum16_50.json"
RUN = HERE / "attribution/accum16_pretrain50"
SPLIT = Path("checkpoints/seed_42/full")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_control(config):
    equivalent = config.copy()
    for key in ("dataset_root", "cache_root"):
        equivalent[key] = str((HERE / equivalent[key]).resolve())
    equivalent.update(smoke_limit=0, smoke_batches=0)
    original = dt.load_checkpoint(HERE / SPLIT / "pretrain/last.pt")
    recipe = original["recipe"]
    if set(k for k, v in recipe.items() if equivalent[k] != v) != {"pretrain_batch_size", "pretrain_lr"}:
        raise ValueError("pretraining plans differ in variables other than accumulation and its LR compensation")
    if equivalent["pretrain_batch_size"] != 4096 or (recipe["pretrain_batch_size"], recipe["pretrain_micro_batch"]) != (256, 256):
        raise ValueError("unexpected micro/effective batch sizes")
    lr = lambda plan: plan["pretrain_lr"] * plan["pretrain_batch_size"] / 256
    if not math.isclose(lr(equivalent), lr(recipe), rel_tol=1e-12) or original["epoch"] != 50:
        raise ValueError("mismatched effective learning rates or a baseline that did not reach epoch 50")
    pose = dt.load_checkpoint(HERE / SPLIT / "last.pt")
    if pose["epoch"] != 30 or pose["best_epoch"] != 30 or pose["parent"]["epoch"] != 50:
        raise ValueError("baseline must have its best, fixed pose epoch at 30 and use a 50-epoch encoder")
    if any(equivalent.get(k) != v for k, v in pose["recipe"].items()):
        raise ValueError("downstream pose recipes do not match")
    manifest = read_json(HERE / "manifests/full/source_seed_42.json")
    pairs = len(manifest["train_subjects"]) * len(manifest["actions"]) * (dt.FRAMES_PER_SEQUENCE - 1)
    micro_batches = math.ceil(pairs / config["pretrain_micro_batch"])
    steps_per_epoch = math.ceil(micro_batches / 16)
    steps = lambda state: {int(row["step"].item()) for row in state["optimizer"]["state"].values()}
    print(f"validated: seed=42 pairs/epoch={pairs} micro_batches/epoch={micro_batches} "
          f"base_updates={sorted(steps(original))} accum_attempted_updates/epoch={steps_per_epoch} "
          f"scheduled_base_lr={lr(equivalent):.9g}", flush=True)
    return manifest, steps_per_epoch, steps, {k: equivalent[k] for k in recipe}


def run_trainer(*options, resume_path=None):
    cmd = [sys.executable, "-B", "-u", str(HERE / "reproduce_dt_pose.py"), "--config", str(CONFIG),
           "--run-dir", str(RUN), *options]
    if resume_path is not None and resume_path.is_file():
        cmd.append("--resume")
    subprocess.run(cmd, cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the comparison without starting training")
    options = parser.parse_args()
    config = read_json(CONFIG)
    manifest, expected_per_epoch, steps, treatment = validate_control(config)
    if options.check:
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        pretrain = RUN / SPLIT / "pretrain/last.pt"
        # Pause once at an absolute epoch to verify grouping and resume the same 50-epoch schedule.
        if not pretrain.is_file() or dt.load_checkpoint(pretrain)["epoch"] < 1:
            run_trainer("--pretrain", "--stop-after-epoch", "1", resume_path=pretrain)
        state = dt.load_checkpoint(pretrain)
        if state["recipe"] != treatment:
            raise ValueError("unexpected treatment checkpoint recipe")
        current_steps = steps(state)
        if len(current_steps) != 1 or not 0 < next(iter(current_steps)) <= expected_per_epoch * state["epoch"]:
            raise ValueError(f"unexpected optimizer update count after {state['epoch']} epochs: {current_steps}")
        if read_json(RUN / "manifests/full/source_seed_42.json") != manifest:
            raise ValueError("baseline and accumulation manifest differ")
        print(f"checked checkpoint: epoch={state['epoch']} AdamW updates={current_steps}", flush=True)
        if state["epoch"] < 50:
            run_trainer("--pretrain", resume_path=pretrain)
        state = dt.load_checkpoint(pretrain)
        if state["epoch"] != 50:
            raise ValueError("pretraining incomplete")
        print(f"completed pretrain: AdamW updates={steps(state)} / {50 * expected_per_epoch} attempts", flush=True)
        pose = RUN / SPLIT / "last.pt"
        if not pose.is_file() or dt.load_checkpoint(pose)["epoch"] < 30:
            run_trainer("--train", "--keep-pose-epochs", "30", resume_path=pose)
        endpoint = dt.load_checkpoint(pose)
        frozen = {k.removeprefix("encoder."): t for k, t in state["state_dict"].items() if k.startswith("encoder.")}
        if endpoint["epoch"] != 30 or endpoint["parent"]["epoch"] != 50 or len(frozen) != 50 or not all(
                torch.equal(t, endpoint["state_dict"][k]) for k, t in frozen.items()):
            raise ValueError("downstream pose did not retain the accumulated pretraining encoder")
        run_trainer("--predict-e04-all", "--eval-epoch", "30")
        if endpoint["best_epoch"] != 30:
            run_trainer("--predict-e04-all")
        baseline = HERE / "results/full/e04_all_seed_42.npz"
        alternative = RUN / "results/full/e04_all_epoch_030_seed_42.npz"
        rows = []
        for name, path, count in (("accum1", baseline, steps(dt.load_checkpoint(HERE / SPLIT / "pretrain/last.pt"))),
                                  ("accum16", alternative, steps(state))):
            score = archived_overall(path)
            if score["unit"] != "mm" or int(score["n_frames"]) != 80190:
                raise ValueError(f"unexpected E04 units or split: {path}")
            rows.append((name, 50, 30, next(iter(count)), score["mpjpe"], score["pa_mpjpe"]))
        with (RUN / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("variant", "pretrain_epochs", "pose_epoch", "adamw_updates", "mpjpe_mm", "pa_mpjpe_mm"))
            writer.writerows(rows)
        print(f"fixed pose epoch comparison: {rows}", flush=True)


if __name__ == "__main__":
    main()
