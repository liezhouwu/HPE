"""Exercise official P3 batch size, cross-epoch accumulation, pose, and all evaluation exports."""
from argparse import Namespace
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

import run_official_p3 as official
from run_official_p3 import dt


def smoke(args):
    fp16 = args.official_config.get("pretrain_autocast_dtype") == "float16"
    if fp16:
        # Make the resumed-vs-continuous GPU comparison reproducible; not enabled in training.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    paths = [official.OFFICIAL / "config/mmfi" / f"{stage}_config.yaml" for stage in ("pretrain", "pose")]
    pre, pose = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths)
    assert args.pretrain_epochs == 100 and args.epochs == pose["total_epoch"] == 50
    assert args.warmup_epochs * pre["total_epoch"] == pre["warmup_epoch"] * args.pretrain_epochs
    assert (args.pretrain_micro_batch, args.pretrain_batch_size, args.pretrain_lr, args.mask_ratio,
            args.pretrain_weight_decay) == tuple(pre[k] for k in ("max_device_batch_size", "batch_size",
                                                              "base_learning_rate", "mask_ratio", "weight_decay"))
    assert (args.batch_size, args.lr, args.seed, args.init_rand_seed) == tuple(pose[k] for k in (
        "batch_size", "base_learning_rate", "seed", "init_rand_seed"))
    feeder = official.load_reference("dtpose_official_feeder", "feeder/mmfi.py")
    for config in (pre, pose):
        config.update(protocol=args.protocol, split_to_use=args.split_to_use)
        split = feeder.decode_config(config)
        assert tuple(split["train_dataset"]["data_form"]) == official.SUBJECTS
        assert all(actions == list(dt.ALL_ACTIONS) for actions in split["train_dataset"]["data_form"].values())
    source = official.SourceFrames(args.dataset_root, True)
    assert len(source.paths) == 810 and len(source) == 239760
    assert len(source) // args.pretrain_micro_batch == 936 and len(source) // args.batch_size == 7492
    for i in (0, 295, 17 * 27 * 296 + 148, len(source) - 1):
        slot, frame = divmod(i, 296)
        for offset, x in enumerate(source[i]):
            raw = source.paths[slot] / "wifi-csi" / f"frame{frame + offset + 1:03d}.mat"
            ref = feeder.MMFi_Dataset.read_frame(None, str(raw)).astype(np.float32)
            np.testing.assert_array_equal(x, ref)
    if getattr(args, "source_cache", False):
        for pairs in (True, False):
            raw = official.SourceFrames(args.dataset_root, pairs=pairs)
            cached = official.SourceFrames(args.dataset_root, pairs=pairs, use_cache=True)
            for i in (0, 295, 17 * 27 * 296 + 148, len(raw) - 1):
                for a, b in zip(raw[i], cached[i], strict=True):
                    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
        print("verified bitwise FP32 source-cache parity for frame pairs and labeled frames", flush=True)
    print("verified official YAML, P3 source index, data loader lengths, and bitwise raw MAT reader parity", flush=True)

    with TemporaryDirectory(prefix=".smoke-official-p3-", dir=dt.HERE) as tmp:
        root = Path(tmp).resolve()
        assert root.is_relative_to(dt.HERE)
        real = Namespace(**vars(args))
        real.work = root / "production_batch"
        torch.cuda.reset_peak_memory_stats()
        batches = 17 if fp16 else 1
        full = official.fit(real, "pretrain", smoke_batches=batches, stop=1)
        assert full["epoch"] == 1 and full["micro_steps"] == batches and full["pending_gradients"]
        if fp16:
            assert full["updates"] == 1 and full["overflow_skips"] == 0
            assert all(t.dtype == torch.float32 and bool(t.isfinite().all()) for t in full["pending_gradients"].values())
        print(f"official 256-pair {'FP16 AMP' if fp16 else 'FP32'} and {args.workers} workers passed; "
              f"peak allocated={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB", flush=True)
        del full
        torch.cuda.empty_cache()

        small = Namespace(**vars(args))
        small.pretrain_epochs, small.warmup_epochs, small.epochs, small.adapt_epochs = 2, 1, 2, 1
        small.pretrain_micro_batch, small.pretrain_batch_size, small.workers = 4, 64, 0
        small.log_interval = 10
        small.official_config = args.official_config | {k: getattr(small, k) for k in (
            "pretrain_epochs", "warmup_epochs", "epochs", "pretrain_micro_batch", "pretrain_batch_size", "workers")}
        small.work = root / "resumed"
        first = official.fit(small, "pretrain", smoke_batches=9, stop=1)
        assert first["updates"] == 0 and first["pending_gradients"] and first["micro_steps"] == 9
        resumed = official.fit(small, "pretrain", smoke_batches=9)
        assert resumed["epoch"] == 2 and resumed["updates"] == 1 and resumed["micro_steps"] == 18
        assert resumed["pending_gradients"] and next(iter(resumed["optimizer"]["state"].values()))["step"].item() == 1
        direct = Namespace(**vars(small))
        direct.work = root / "continuous"
        uninterrupted = official.fit(direct, "pretrain", smoke_batches=9)
        assert resumed["scheduler"] == uninterrupted["scheduler"]
        if fp16:
            assert first["grad_scaler"]["scale"] == 1024
            assert resumed["grad_scaler"] == uninterrupted["grad_scaler"]
            assert resumed["grad_scaler"]["_growth_tracker"] == 1
            assert resumed["overflow_skips"] == uninterrupted["overflow_skips"] == 0
        assert torch.equal(resumed["rng"]["torch"], uninterrupted["rng"]["torch"])
        assert all(torch.equal(a, b) for a, b in zip(resumed["rng"]["cuda"], uninterrupted["rng"]["cuda"], strict=True))
        np.testing.assert_array_equal(resumed["rng"]["numpy"][1], uninterrupted["rng"]["numpy"][1])
        assert resumed["rng"]["numpy"][2:] == uninterrupted["rng"]["numpy"][2:]
        for field in ("pending_gradients", "state_dict"):
            for key, value in resumed[field].items():
                torch.testing.assert_close(value, uninterrupted[field][key], rtol=3e-5, atol=1e-6)
        print("cross-epoch pending gradients: paused/resumed and continuous runs agree at FP32 tolerance", flush=True)
        assert official.fit(small, "train", smoke_batches=1, stop=1)["epoch"] == 1
        dec = official.fit(small, "train", smoke_batches=1)
        assert dec["epoch"] == 2 and dec["updates"] == 2
        assert "grad_scaler" not in dec
        for key, value in resumed["state_dict"].items():
            if key.startswith("encoder."):
                assert torch.equal(value, dec["state_dict"][key.removeprefix("encoder.")])
        assert official.fit(small, "train", smoke_batches=1)["epoch"] == 2
        # The actual project evaluator, with one complete sequence per setting.
        for shot, count in dt.SHOT_FRAME_COUNTS.items():
            data = dt.DTPoseFrames(small, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS, shot=shot)
            assert len(data) == count * 27 and all(seq[1] == "S31" for seq in data.sequences)
        small.smoke_limit, small.smoke_batches = 1, 1
        small.adapt_shot = "4shot"
        small.action = "adapt-s31"
        official.run(small)
        for setting, subject in (("e04_all", "S31"), ("zero_label", "S32"), ("s31_adapt", "S32")):
            out = dt.predict_target(small, setting)
            with np.load(out, allow_pickle=False) as archive:
                assert archive["predictions"].shape == (1, 297, 17, 3)
                assert json.loads(archive["metadata"].item())[0]["subject"] == subject
            with out.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            assert [r["row_type"] for r in rows] == ["sequence", "subject", "overall"]
            assert all(r["unit"] == "mm" and r["n_frames"] == "297" for r in rows)
    print("official P3 smoke passed (no formal checkpoints or results written)", flush=True)
