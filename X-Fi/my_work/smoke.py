"""One-batch checks per stage using real MMFi CSI, plus one full clip per test setting."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from run import (HERE, SETTINGS, WifiFrames, load_stage, predict, raw_frames, sequences,
                 source_split, test_sequences, train_stage)
from models.mynetwork import posenet
from xfi_csi import XFiCSI


def smoke_test(args):
    train, val = source_split(args.seed)
    assert len(train) == 24 and len(val) == 6 and set(train).isdisjoint(val)
    assert len(sequences(train)) == 648 and len(sequences(val)) == 162
    assert len(sequences(("S31",))) == 27
    for setting, count in zip(SETTINGS, (270, 243, 243)):
        seqs = test_sequences(setting)
        assert len(seqs) == count and {e for e, _, _ in seqs} == {"E04"}
        assert any(s == "S31" for _, s, _ in seqs) == (setting == "e04_all")

    key = sequences(train)[0]
    ds = WifiFrames(args.dataset_root, args.cache_root, [key], labels=True)
    csi, pose = ds[0]
    assert csi.shape == (3, 114, 10) and pose.shape == (17, 3)
    np.testing.assert_allclose(csi, raw_frames(args.dataset_root.joinpath(*key))[0, 0], rtol=1e-5, atol=1e-6)
    official = HERE.parent / "MMFi_HPE-20261208T101108Z-1-001" / "MMFi_HPE"
    # The user-supplied legacy pickle is an nn.Module. Only this smoke check deserializes it.
    backbone = torch.load(official / "backbones/backbones/protocol3_random_1.pkl",
                          map_location="cpu", weights_only=False)
    model = XFiCSI(backbone).eval()
    sample = torch.as_tensor(csi[None], device=args.device)
    model.to(args.device)
    with torch.inference_mode():
        pred = model(sample)
        assert pred.shape == (1, 17, 3) and pred.isfinite().all()
    full = torch.load(official / "pre-trained_weights/pre-trained_weights/mmfi_hpe_checkpoint.pt",
                      map_location="cpu", weights_only=True)
    model.load_state_dict({key: full[key] for key in model.state_dict()}, strict=True)
    with torch.inference_mode():
        pred = model(sample)
        assert pred.shape == (1, 17, 3) and pred.isfinite().all()
    del model, full, backbone
    print("smoke: published backbone and complete X-Fi weights both loaded for CSI forward", flush=True)

    args.batch_size, args.epochs, args.workers, args.resume = 2, 1, 0, False
    with TemporaryDirectory(prefix=".smoke_", dir=HERE) as directory:
        args.out = Path(directory) / "checkpoints"
        args.results = Path(directory) / "results"
        train_stage(args, "pretrain-csi", smoke=True)
        train_stage(args, "train", smoke=True)
        args.resume, args.epochs = True, 2
        train_stage(args, "train", smoke=True)
        last = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        assert last["epoch"] == 2 and len(last["history"]) == 2
        assert all(entry["step"].item() == 2 for entry in last["optimizer"]["state"].values())
        source = load_stage(args, "train")
        csi_state = load_stage(args, "pretrain-csi")
        for name, tensor in source.items():
            if name.startswith("feature_extractor.csi_extractor.part."):
                _, _, _, slot, rest = name.split(".", 4)
                encoder = ("conv1", "bn1", "relu", "layer1", "layer2", "layer3", "layer4")[int(slot)]
                assert torch.equal(tensor, csi_state[f"encoder_{encoder}.{rest}"])
        args.resume, args.epochs = False, 1
        train_stage(args, "adapt-s31", smoke=True)
        adapted = load_stage(args, "adapt-s31")
        assert all(torch.equal(source[name], adapted[name]) for name in source if name.startswith("feature_extractor."))
        assert not torch.equal(source["X_Fusion_block.regression_head.fc.weight"],
                               adapted["X_Fusion_block.regression_head.fc.weight"])
        args.batch_size = 16
        for setting in SETTINGS:
            csv_path = predict(args, setting, smoke=True)
            with csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            assert [r["row_type"] for r in rows] == ["sequence", "subject", "overall"]
            assert all(r["unit"] == "mm" and r["n_frames"] == "297" for r in rows)
    print("smoke test passed: split, cache, weights, frozen encoder, resume, S31 adaptation and three archives")
