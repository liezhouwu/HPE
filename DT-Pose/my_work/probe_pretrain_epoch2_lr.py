"""Isolate the official pretraining learning-rate schedule at the epoch-2 cutoff."""
from argparse import ArgumentParser
import math
import msvcrt

import numpy as np
import torch
import yaml

from probe_pretrain_epoch1_precision import load_trial
from probe_pretrain_epoch2_sampler import CHECKPOINT, OUT as SAMPLER, runner
from probe_source_root import official_encoder_contrast

OUT = SAMPLER.with_name("official_p3_pretrain_lr_epoch2")
CONTROL = SAMPLER / "exhaust" / CHECKPOINT
CUTOFF = 2


def lr(epoch, warmup, total, base):
    return base * min((epoch + 1) / (warmup + 1e-8), 0.5 * (math.cos(epoch / total * math.pi) + 1))


def check_state(checkpoint, recipe):
    assert checkpoint["recipe"] == recipe
    assert (checkpoint["phase"], checkpoint["epoch"], checkpoint["micro_steps"], checkpoint["updates"],
            checkpoint["overflow_skips"]) == ("pretrain", CUTOFF, 1872, 117, 0)
    base = recipe["pretrain_lr"] * recipe["pretrain_batch_size"] / 256
    expected = lr(CUTOFF, recipe["warmup_epochs"], recipe["pretrain_epochs"], base)
    assert math.isclose(checkpoint["optimizer"]["param_groups"][0]["lr"], expected, rel_tol=1e-12)
    assert checkpoint["scheduler"]["last_epoch"] == CUTOFF


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="train just the official-schedule arm to epoch 2")
    cli = parser.parse_args()
    torch.set_num_threads(1)
    args, _ = load_trial()
    del _
    args.work = OUT
    dt = runner.dt
    args.official_config["epoch_iterator"] = "exhaust"
    control_recipe = {key: getattr(args, key) for key in dt.COMMON_KEYS}
    control_recipe.update(args.official_config, dataset_root=args.dataset_root, profile=runner.RECIPE,
                          device=args.device, smoke_batches=0)
    old = dt.load_checkpoint(CONTROL)
    check_state(old, control_recipe)
    yaml_path = runner.OFFICIAL / "config/mmfi/pretrain_config.yaml"
    official = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    schedule = dict(pretrain_epochs=official["total_epoch"], warmup_epochs=official["warmup_epoch"])
    trial_recipe = control_recipe | schedule
    assert (control_recipe["pretrain_epochs"], control_recipe["warmup_epochs"]) == (100, 10)
    assert (schedule["pretrain_epochs"], schedule["warmup_epochs"]) == (400, 40)
    for key, value in schedule.items():
        setattr(args, key, value)
    args.official_config.update(schedule)
    base = args.pretrain_lr * args.pretrain_batch_size / 256
    applied = {label: [lr(e, recipe["warmup_epochs"], recipe["pretrain_epochs"], base) for e in range(CUTOFF)]
               for label, recipe in (("local_100_10", control_recipe), ("official_400_40", trial_recipe))}
    assert all(math.isclose(a / b, 4, rel_tol=1e-9)
               for a, b in zip(applied["local_100_10"], applied["official_400_40"], strict=True))
    print(f"PRETRAIN_LR_PREFLIGHT cutoff={CUTOFF} updates=117 applied_lr={applied}", flush=True)
    if not cli.run:
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        path = OUT / CHECKPOINT
        if path.is_file() and dt.load_checkpoint(path)["epoch"] > CUTOFF:
            raise ValueError(f"Checkpoint exceeds the fixed diagnostic cutoff: {path}")
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        trial = runner.fit(args, "pretrain", stop=CUTOFF)
        check_state(trial, trial_recipe)
        a, b = old["rng"], trial["rng"]
        assert a["python"] == b["python"] and torch.equal(a["torch"], b["torch"])
        assert a["numpy"][0] == b["numpy"][0] and a["numpy"][2:] == b["numpy"][2:]
        np.testing.assert_array_equal(a["numpy"][1], b["numpy"][1])
        assert all(torch.equal(x, y) for x, y in zip(a["cuda"], b["cuda"], strict=True))
        assert old["grad_scaler"] == trial["grad_scaler"]
        losses = {name: state["rows"][-1][1:3] for name, state in zip(applied, (old, trial), strict=True)}
        dt.atomic_save(OUT / "schedule_comparison.json", dict(diagnostic_only=True, pretrain_epochs=CUTOFF,
                       updates_per_arm=117, sampler="exhaust", precision="float16", rng_equal=True,
                       train_lr_by_epoch=applied, epoch_2_train_mse_and_loss=losses, control=str(CONTROL)))
        del old, trial
        official_encoder_contrast(tuple((label, ckpt, CUTOFF) for label, ckpt in zip(applied, (CONTROL, path), strict=True)),
                                  filename=f"{OUT.name}/root_probe.csv")


if __name__ == "__main__":
    main()
