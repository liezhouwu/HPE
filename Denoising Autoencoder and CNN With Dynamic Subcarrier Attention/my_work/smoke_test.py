"""Bounded validation on real CSI, using one batch per training phase."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

from model import DenoisingAutoencoder, ENCODED_SHAPE, PoseModel, PROFILES, add_noise
from mmfi_data import HERE, SETTINGS, SOURCE, TARGET, MMFiFrames, source_split
from reproduce_sdy_cnn import (
    dataset_for, fit, forward_loss, loader_for, manifest_for, predict_action, save_results,
)


def smoke_test(args):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train, validation = source_split(args.seed, args.validation_ratio)
    assert set(train).isdisjoint(validation) and set(train + validation) == set(SOURCE)
    for setting, expected in (("e04_all", 270), ("zero_label", 243), ("s31_adapt", 243)):
        assert len(dataset_for(args, SETTINGS[setting]).sequences) == expected
    assert TARGET[0] not in SETTINGS["zero_label"] and TARGET[0] not in SETTINGS["s31_adapt"]
    assert len(dataset_for(args, train, labeled=True).sequences) == len(train) * 27
    assert len(dataset_for(args, validation, labeled=True).sequences) == len(validation) * 27
    assert len(dataset_for(args, TARGET[:1], labeled=True).sequences) == 27

    def one_action(subjects, labeled=False):
        return MMFiFrames(args.dataset_root, args.cache_roots, subjects, labeled=labeled,
                          actions=("A01",), frames=(0, 148))

    source_data = one_action(train[:1], labeled=True)
    source_loader = loader_for(source_data, args, 2, shuffle=True)
    validation_loader = loader_for(one_action(validation[:1], labeled=True), args, 2, shuffle=False)
    source_batch = next(iter(source_loader))
    csi = source_batch["csi"].to(args.device)
    assert csi.shape == (2, 3, 114, 10) and torch.isfinite(csi).all()
    assert csi.amin() >= 0 and csi.amax() <= 1
    ae = DenoisingAutoencoder().to(args.device)
    loss, reconstructed, _ = forward_loss(ae, {"csi": csi}, args.device, "ae", 0.3)
    assert reconstructed.shape == csi.shape and torch.isfinite(loss)
    loss.backward()
    assert ae.encoder[0][0].weight.grad.abs().sum() > 0
    assert ae.encoder(csi).shape[1:] == ENCODED_SHAPE
    noisy = add_noise(csi, 0.30)
    for profile in PROFILES:
        model = PoseModel(profile).to(args.device).eval()
        with torch.no_grad():
            sample = noisy if profile == "noisy30" else csi
            prediction = model(sample)
            assert prediction.shape == (2, 17, 3) and torch.isfinite(prediction).all()
            features = model.encoder(sample) if model.encoder is not None else sample
            for layer in model.dynamic:
                attention = layer.kernel_attention(features)
                torch.testing.assert_close(attention.sum(dim=-1), torch.ones(2, device=args.device))
                # Deep, untrained stacks can map similar frames to the same
                # float32 attention. Probe input dependence at each layer.
                probe = torch.cat([torch.zeros_like(features[:1]), torch.ones_like(features[:1])])
                probe_attention = layer.kernel_attention(probe)
                assert not torch.equal(probe_attention[0], probe_attention[1]), profile
                # Compare grouped convolution with independent per-sample inference.
                torch.testing.assert_close(layer(features), torch.cat([layer(x) for x in features.split(1)]),
                                           rtol=1e-4, atol=1e-6)
                features = layer(features)

    model = PoseModel("denoised").to(args.device)
    model.encoder.load_state_dict(ae.encoder.state_dict())
    frozen = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    adapt_loader = loader_for(one_action(TARGET[:1], labeled=True), args, 2, shuffle=False)
    adapt_batch = next(iter(adapt_loader))
    loss, _, _ = forward_loss(model, adapt_batch, args.device, "adapt", 0.0)
    loss.backward()
    assert model.dynamic[0].attention[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(torch.equal(v, frozen[k]) for k, v in model.encoder.state_dict().items())

    with tempfile.TemporaryDirectory(prefix=".smoke_", dir=HERE) as temp:
        out = Path(temp).resolve()
        assert out.parent == HERE
        trial = argparse.Namespace(**(vars(args) | {"profile": "denoised", "workers": 0,
                                                   "resume": False, "log_interval": 1}))
        manifest = manifest_for(trial)
        # Validate RMSprop/scheduler round-trip with two single-batch epochs.
        ae_train = loader_for(one_action(train[:1]), trial, 2, shuffle=True)
        ae_val = loader_for(one_action(validation[:1]), trial, 2, shuffle=False)
        fit(trial, "ae", ae, ae_train, ae_val, out / "ae", 1, 0.30, manifest)
        trial.resume = True
        fit(trial, "ae", DenoisingAutoencoder(), ae_train, ae_val, out / "ae", 2, 0.30, manifest)
        trial.resume = False
        ae_ckpt = torch.load(out / "ae" / "last.pt", weights_only=True, map_location="cpu")
        assert ae_ckpt["scheduler"]["last_epoch"] == 2
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        state_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(args.device) if args.device.type == "cuda" else None
        fit(trial, "source", model, source_loader, validation_loader, out / "resume", 1, 0.0, manifest)
        trial.resume = True
        fit(trial, "source", PoseModel("denoised"), source_loader, validation_loader,
            out / "resume", 2, 0.0, manifest)
        trial.resume = False
        continuous = PoseModel("denoised")
        continuous.load_state_dict(initial)
        torch.set_rng_state(state_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device=args.device)
        fit(trial, "source", continuous, source_loader, validation_loader, out / "continuous", 2, 0.0, manifest)
        resumed = torch.load(out / "resume" / "last.pt", weights_only=True, map_location="cpu")
        assert [row["epoch"] for row in resumed["history"]] == [1, 2]
        for key, state in continuous.state_dict().items():
            torch.testing.assert_close(resumed["state_dict"][key], state.cpu(), rtol=1e-6, atol=1e-7)
        for key, state in frozen.items():
            torch.testing.assert_close(resumed["state_dict"][f"encoder.{key}"], state.cpu())

        # S31-only optimization keeps the source encoder frozen.
        source_path = out / "continuous" / "best.pt"
        source = torch.load(source_path, weights_only=True, map_location="cpu")
        continuous.load_state_dict(source["state_dict"])
        fit(trial, "adapt", continuous, adapt_loader, None, out / "adapt", 1, 0.0, manifest, source_path)
        stage = torch.load(out / "s31_adapt_full.pt", weights_only=True, map_location="cpu")
        assert stage["identity"]["adapt_subject"] == "S31"
        for key, state in frozen.items():
            torch.testing.assert_close(stage["state_dict"][f"encoder.{key}"], state.cpu())

        test = one_action(TARGET[1:2])
        test_csi, test_pose = test.action(0)
        assert test_pose is None
        baseline = PoseModel("denoised").to(args.device).eval()
        baseline.load_state_dict(source["state_dict"])
        pred = predict_action(baseline, test_csi, 64, args.device, 0.0, args.seed)
        archive = out / "smoke.npz"
        row = save_results(archive, pred[None], test.sequences, "zero_label", args.dataset_root)
        assert np.isfinite(float(row["mpjpe"])) and np.isfinite(float(row["pa_mpjpe"]))
        with archive.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["row_type"] for r in rows] == ["sequence", "subject", "overall"]
        assert all(r["unit"] == "mm" and r["n_frames"] == "297" for r in rows)
    print("smoke test passed: splits, real CSI, all profiles, AE/pose gradients, frozen encoder, "
          "checkpoint resume parity and shared per-subject evaluation", flush=True)
