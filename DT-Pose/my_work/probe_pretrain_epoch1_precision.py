"""One-epoch pretrain precision A/B using the archived seed-42 TF32 control."""
from argparse import ArgumentParser
import msvcrt

import numpy as np
import torch

import run_official_p3 as runner
from probe_official_pose_trajectory import load_args, read
from probe_source_root import official_encoder_contrast

OUT = runner.HERE / "attribution/official_p3_precision_epoch1"
CHECKPOINT = "checkpoints/seed_42/full/pretrain/last.pt"
CONTROL = runner.HERE / "official_p3_tf32_run" / CHECKPOINT


def load_trial():
    args = load_args()
    args.work = OUT
    args.dataset_root = str((runner.HERE / args.dataset_root).resolve())
    args.device = "cuda"
    args.source_train_shot = "full"
    args.source_cache = True
    args.official_config = read("official_p3.json") | {"cuda_matmul_precision": "tf32"}
    control = runner.dt.load_checkpoint(CONTROL)
    recipe = {key: getattr(args, key) for key in runner.dt.COMMON_KEYS}
    recipe.update(args.official_config, dataset_root=args.dataset_root, profile=runner.RECIPE, device=args.device,
                  smoke_batches=0)
    assert control["recipe"] == recipe, "Installed config no longer matches the archived control"
    assert (control["phase"], control["epoch"], control["micro_steps"], control["updates"]) == (
        "pretrain", 1, 936, 58)
    assert runner.dt.checkpoint_root(args) / "pretrain/last.pt" == OUT / CHECKPOINT
    runner.check_source_cache(args.dataset_root)
    args.official_config["pretrain_autocast_dtype"] = "float16"
    return args, control


def compare(control, trial):
    assert trial["recipe"] == control["recipe"] | {"pretrain_autocast_dtype": "float16"}
    assert (trial["epoch"], trial["micro_steps"], trial["phase"]) == (1, control["micro_steps"], "pretrain")
    skips = trial["overflow_skips"]
    assert trial["updates"] + skips == control["updates"]
    assert trial["scheduler"] == control["scheduler"]
    a, b = control["rng"], trial["rng"]
    assert a["python"] == b["python"] and a["numpy"][0] == b["numpy"][0] and a["numpy"][2:] == b["numpy"][2:]
    np.testing.assert_array_equal(a["numpy"][1], b["numpy"][1])
    assert torch.equal(a["torch"], b["torch"])
    assert all(torch.equal(x, y) for x, y in zip(a["cuda"], b["cuda"], strict=True))
    prev, next_ = control["state_dict"], trial["state_dict"]
    keys = [k for k in prev if k.startswith("encoder.")]
    assert keys and prev.keys() == next_.keys()
    print(f"PRETRAIN_PRECISION first_epoch rng=equal micro_steps={trial['micro_steps']} "
          f"updates={control['updates']}/{trial['updates']} fp16_skips={skips} "
          f"encoder_max_abs_delta={max(float((prev[k] - next_[k]).abs().max()) for k in keys):.6g}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run exactly one FP16 epoch, then score frozen roots")
    cli = parser.parse_args()
    args, control = load_trial()
    print("CONTROL_OK seed=42 schedule=100/10 cutoff=1 micro_steps=936 updates=58 sampler=legacy", flush=True)
    if not cli.run:
        return
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        trial = runner.fit(args, "pretrain", stop=1)
        compare(control, trial)
        del control, trial
        official_encoder_contrast((("tf32", CONTROL, 1), ("fp16", OUT / CHECKPOINT, 1)),
                                  filename="official_p3_precision_epoch1/root_probe.csv")


if __name__ == "__main__":
    main()
