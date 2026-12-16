"""Real-cache smoke tests; never read/write formal run checkpoints or results."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import reproduce_dt_pose as dt
from csi_cache import load_cached_action


def smoke_test(args):
    torch.set_num_threads(2)
    rates = [dt.pretrain_lr_factor(e, 50, 5) for e in range(51)]
    np.testing.assert_allclose(rates[:5], [0.2, 0.4, 0.6, 0.8, 1.0])
    assert rates[5] == 1.0 and rates[-2] > rates[-1] == 0.0
    assert np.all(np.diff(rates[5:]) < 0)
    np.testing.assert_allclose([dt.contrastive_weight(e, 50) for e in (1, 50)], [0.0001, 0.01])
    manifest = dt.source_manifest(args)
    reference = dt.ROOT / "MetaFi++" / "my_work" / "manifests" / f"source_seed_{args.seed}.json"
    if reference.is_file():
        expected = json.loads(reference.read_text(encoding="utf-8-sig"))
        if all(expected.get(k) == manifest[k] for k in ("validation_ratio", "source_train_shot")):
            assert json.loads(json.dumps(manifest)) == expected
    src = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["train_subjects"], shot=args.source_train_shot)
    val = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["validation_subjects"])
    assert len(src.sequences) + len(val.sequences) == 810
    assert not {seq[1] for seq in src.sequences} & {seq[1] for seq in val.sequences}
    assert len(val.frame_indices) == 297
    for shot, count in dt.SHOT_FRAME_COUNTS.items():
        ds = dt.DTPoseFrames(args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS, shot=shot)
        assert len(ds) == 27 * count and ds.frame_indices == dt.segment_frame_indices(shot)
        assert {seq[1] for seq in ds.sequences} == {"S31"}
        assert ds[0]["pose"].shape == (17, 3)
    full_pairs = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["train_subjects"], mode="pairs")
    assert full_pairs.frame_indices == tuple(range(296))
    frames = load_cached_action(args.cache_root, *full_pairs.sequences[0][:3])
    pair = full_pairs[295]
    assert set(pair) == {"csi", "next_csi"} and pair["csi"].shape == (3, 114, 10)
    np.testing.assert_array_equal(pair["csi"], frames[295])
    np.testing.assert_array_equal(pair["next_csi"], frames[296])
    for subjects, n in [(dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS, 270), (dt.TARGET_SUBJECTS, 243)]:
        target = dt.DTPoseFrames(args, dt.TARGET_SCENES, subjects, mode="predict")
        assert len(target) == 297 * n and {s[1] for s in target.sequences} == set(subjects)
        assert set(target[0]) == {"csi"}
    print(f"split checks passed: source {len(src.sequences)}/{len(val.sequences)} train/val, "
          "E04 270/243 test sequences, S31 27 adaptation sequences, all six shot modes", flush=True)

    with TemporaryDirectory(prefix=".smoke-", dir=dt.HERE) as tmp:
        tiny = argparse.Namespace(**vars(args))
        tiny.work = Path(tmp)
        tiny.cudnn_benchmark, tiny.workers, tiny.log_interval = False, 0, 1
        tiny.smoke_limit = tiny.smoke_batches = 1
        tiny.source_train_shot = tiny.adapt_shot = "4shot"
        tiny.pretrain_epochs = tiny.epochs = tiny.adapt_epochs = 2
        tiny.warmup_epochs = 1
        tiny.pretrain_batch_size, tiny.pretrain_micro_batch, tiny.batch_size = 4, 2, 8
        root = dt.checkpoint_root(tiny)
        pretrain_last = root / "pretrain" / "last.pt"
        for stage, last in [("pretrain", pretrain_last), ("train", root / "last.pt"),
                            ("adapt", root / "adapt_4shot" / "last.pt")]:
            tiny.resume, tiny.stop_after_epoch = False, 1
            dt.train_stage(tiny, stage)
            first = dt.load_checkpoint(last)
            assert first["epoch"] == 1 and first["optimizer"]["param_groups"]
            if stage == "pretrain":
                assert first["optimizer"]["state"] and first["scheduler"]["last_epoch"] == 1
            if tiny.amp and tiny.device.startswith("cuda"):
                assert first["scaler"] is not None
            tiny.resume, tiny.stop_after_epoch = True, None
            dt.train_stage(tiny, stage)
            final = dt.load_checkpoint(last)
            assert final["epoch"] == len(final["rows"]) == 2
            assert final["rows"][0] == first["rows"][0]
            assert final["elapsed"] >= first["elapsed"]
            assert json.loads((last.parent / "training_time.json").read_text())["status"] == "completed"
            if stage == "pretrain":
                baseline = argparse.Namespace(**vars(tiny))
                baseline.work, baseline.resume = tiny.work / "continuous", False
                dt.train_stage(baseline, "pretrain")
                direct = dt.load_checkpoint(dt.checkpoint_root(baseline) / "pretrain" / "last.pt")
                assert direct["scheduler"] == final["scheduler"]
                assert np.array_equal(final["rng"]["numpy"][1], direct["rng"]["numpy"][1])
                assert torch.equal(final["rng"]["torch"], direct["rng"]["torch"])
                # Low-precision GPU kernels are not necessarily bitwise deterministic.
                tol = dict(rtol=1e-3, atol=2e-5) if tiny.amp and tiny.device.startswith("cuda") else dict(rtol=0, atol=0)
                for name, value in direct["state_dict"].items():
                    torch.testing.assert_close(final["state_dict"][name], value, msg=lambda msg: f"{name}: {msg}", **tol)
            del first, final
        with (root / "source_validation.csv").open(newline="") as f:
            rows = list(csv.reader(f))
        assert tuple(rows[0]) == dt.SOURCE_CSV and [int(r[0]) for r in rows[1:]] == [1, 2]
        source = dt.load_checkpoint(root / "best.pt")
        adapted = dt.load_checkpoint(dt.adaptation_path(tiny))
        pretrain = dt.load_checkpoint(pretrain_last)
        assert source["val_mpjpe"] == min(float(row[2]) for row in rows[1:])
        assert adapted["adapt_subject"] == "S31" and adapted["parent"]["epoch"] == source["epoch"]
        frozen = [name for name, p in dt.pose_model().named_parameters() if not p.requires_grad]
        assert frozen and all(torch.equal(pretrain["state_dict"]["encoder." + k], source["state_dict"][k])
                              and torch.equal(source["state_dict"][k], adapted["state_dict"][k]) for k in frozen)
        assert not torch.equal(source["state_dict"]["pose_prompt"], adapted["state_dict"]["pose_prompt"])
        for setting in dt.SETTINGS:
            out = dt.predict_target(tiny, setting)
            with np.load(out, allow_pickle=False) as archive:
                assert archive["predictions"].shape == (1, 297, 17, 3)
                meta = json.loads(archive["metadata"].item())
                assert meta[0]["subject"] == ("S31" if setting == "e04_all" else "S32")
            with out.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            assert [r["row_type"] for r in rows] == ["sequence", "subject", "overall"]
            assert all(r["setting"] == setting and r["unit"] == "mm" and int(r["n_frames"]) == 297 and
                       np.isfinite([float(r["mpjpe"]), float(r["pa_mpjpe"])]).all() for r in rows)
    print("smoke test passed: real CSI/XYZ, MMFi MAE/pose/S31 updates, epoch resume, frozen encoder, "
          "all three prediction/evaluation exports (one action per setting; not benchmark results)", flush=True)
