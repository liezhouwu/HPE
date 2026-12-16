"""Bounded end-to-end checks using real MMFi files and the official GraphPose-Fi network."""
from copy import copy
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from mmfi import FRAMES_PER_SEQUENCE, S31, TEST_SUBJECTS, MMFiFrames, source_split


def smoke_test(args, pipeline):
    args = copy(args)
    args.seed = 44
    args.batch_size = 4
    args.max_device_batch_size = 2
    args.epochs = args.adapt_epochs = 2
    args.workers = 0
    args.resume = False
    train, val = source_split(args.seed)
    manifest = pipeline.ROOT / "MetaFi++/my_work/manifests/source_seed_44.json"
    reference = json.loads(manifest.read_text(encoding="utf-8-sig"))
    assert list(train) == reference["train_subjects"] and list(val) == reference["validation_subjects"]
    assert len(train) == 24 and len(val) == 6 and not set(train) & set(val)
    source = MMFiFrames(args.dataset_root, args.cache_root, train, labels=True,
                        frame_count=pipeline.SOURCE_TRAIN_FRAMES)
    held_out = MMFiFrames(args.dataset_root, args.cache_root, val, labels=True)
    s31 = MMFiFrames(args.dataset_root, args.cache_root, S31, labels=True)
    for data, expected in ((source, 648), (held_out, 162), (s31, 27)):
        assert len(data.sequences) == expected
    assert {scene for scene, _, _ in source.sequences + held_out.sequences} == {"E01", "E02", "E03"}
    assert {(scene, subject) for scene, subject, _ in s31.sequences} == {("E04", "S31")}
    for setting, subjects in TEST_SUBJECTS.items():
        full = MMFiFrames(args.dataset_root, args.cache_root, subjects, labels=False)
        expected = 270 if setting == "e04_all" else 243
        assert len(full) == expected * FRAMES_PER_SEQUENCE
        assert {subject for _, subject, _ in full.sequences} == set(subjects)
    print("smoke: P3 sequence counts and source/target partition passed", flush=True)

    one = ("A01",)
    train_data = MMFiFrames(args.dataset_root, args.cache_root, train[:1], labels=True, frame_count=4, actions=one)
    val_data = MMFiFrames(args.dataset_root, args.cache_root, val[:1], labels=True, frame_count=2, actions=one)
    adapt_data = MMFiFrames(args.dataset_root, args.cache_root, S31, labels=True, frame_count=2, actions=one)
    csi, gt = train_data[0]
    raw_data = MMFiFrames(args.dataset_root, None, train[:1], labels=True, frame_count=4, actions=one)
    raw_csi, raw_gt = raw_data[0]
    assert csi.shape == (3, 114, 10) and gt.shape == (17, 3)
    np.testing.assert_allclose(csi, raw_csi, rtol=5e-4, atol=3e-4)
    np.testing.assert_array_equal(gt, raw_gt)
    assert pipeline.evaluate_predictions_mm(gt[None], gt[None]) == (0.0, 0.0)
    print("smoke: cached/raw CSI and XYZ frame alignment passed", flush=True)

    with TemporaryDirectory(prefix="smoke_", dir=pipeline.HERE) as folder:
        out = Path(folder)
        pipeline.fit(args, train_data, val_data, out, stop_after=1)
        args.resume = True
        pipeline.fit(args, train_data, val_data, out)
        args.resume = False
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        assert state["epoch"] == state["scheduler"]["last_epoch"] == 2
        assert all(item["step"].item() == 2 for item in state["optimizer"]["state"].values())
        assert state["optimizer"]["state"]
        if args.fp16_encoder:
            assert state["resume_config"]["fp16_encoder"]
            assert state["scaler"]["_growth_tracker"] == 2
        del state
        with (out / "source_validation.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            assert tuple(reader.fieldnames) == pipeline.CSV_FIELDS
            assert [int(row["epoch"]) for row in reader] == [1, 2]
        report = json.loads((out / "training_time.json").read_text(encoding="utf-8"))
        assert report["status"] == "completed" and report["completed_epochs"] == 2
        source_checkpoint = out / "best.pt"
        adapted = out / "adapt"
        pipeline.fit(args, adapt_data, None, adapted, adaptation=True, source=source_checkpoint, stop_after=1)
        args.resume = True
        pipeline.fit(args, adapt_data, None, adapted, adaptation=True)
        args.resume = False
        adapt_checkpoint = adapted / "s31_adapt_full.pt"
        adapt_state = pipeline.load_model_checkpoint(adapt_checkpoint, "s31_adapt")
        assert adapt_state["adapt_subject"] == "S31" and adapt_state["epoch"] == 2
        del adapt_state

        # Each setting performs actual inference on one whole sequence. The evaluator owns test labels.
        for setting, subjects in TEST_SUBJECTS.items():
            dataset = MMFiFrames(args.dataset_root, args.cache_root, subjects[:1], labels=False, actions=one)
            checkpoint = adapt_checkpoint if setting == "s31_adapt" else source_checkpoint
            inference_args = copy(args)
            inference_args.max_device_batch_size = 4
            with patch("mmfi.poses", side_effect=AssertionError("inference accessed pose labels")):
                csv_path = pipeline.predict(inference_args, setting, dataset, checkpoint, out / "results")
            with np.load(csv_path.with_suffix(".npz"), allow_pickle=False) as archive:
                assert archive["predictions"].shape == (1, FRAMES_PER_SEQUENCE, 17, 3)
            with csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            assert [row["row_type"] for row in rows] == ["sequence", "subject", "overall"]
            assert all(row["setting"] == setting and row["unit"] == "mm"
                       and int(row["n_frames"]) == FRAMES_PER_SEQUENCE for row in rows)
            assert rows[1]["subject"] == subjects[0]

    lines = (pipeline.HERE / "official_sha256.txt").read_text(encoding="ascii").splitlines()
    for line in lines:
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((pipeline.HERE.parent / "official_code" / name).read_bytes()).hexdigest() == sha
    print("smoke test passed: source/adaptation resume, three prediction modes, per-subject metrics, official files", flush=True)
