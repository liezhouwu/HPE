"""Separate E04 checkpoint gaps into predicted root and root-relative pose terms."""
from argparse import ArgumentParser
import csv
from itertools import product

import numpy as np
import torch

from probe_official_pose_trajectory import OUT, RUN, dt, head, load_args
from summarize_pose_attribution import load_predictions


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("epoch", type=int, help="a saved control-arm epoch to compare to formal epoch 50")
    parser.add_argument("--compare-samplers", action="store_true",
                        help="compare historical and exhaust-loader heads at the same epoch")
    cli = parser.parse_args()
    epoch = cli.epoch
    args = load_args()
    path = OUT / f"epoch_{epoch:03}.pt"
    snapshot = dt.load_checkpoint(path)
    assert snapshot["epoch"] == epoch
    if cli.compare_samplers:
        alternative = dt.load_checkpoint(OUT.with_name(OUT.name + "_exhaust") / path.name)
        assert alternative["epoch"] == epoch
    data = dt.DTPoseFrames(args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS, mode="predict")
    expected = [s[:3] for s in data.sequences]
    archived = load_predictions(RUN / "results/full/e04_all_seed_42.npz", expected)
    truth = np.stack([np.load(s[3] / "ground_truth.npy", allow_pickle=False) for s in data.sequences])
    assert archived.shape == truth.shape == (270, 297, 17, 3)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    model = dt.pose_model().cuda().eval()
    ckpt = dt.load_checkpoint(RUN / "checkpoints/seed_42/full/best.pt")
    assert ckpt["epoch"] == 50
    model.load_state_dict(ckpt["state_dict"])
    predicted = np.empty_like(archived).reshape(-1, 17, 3)
    reference = archived.reshape(predicted.shape)
    features = []
    offset = 0
    max_delta = 0.0
    with torch.inference_mode():
        for batch in dt.make_loader(args, data):
            pred, feature = model(batch["csi"].cuda())
            max_delta = max(max_delta, float(np.abs(pred.cpu().numpy() - reference[offset:offset+len(pred)]).max()))
            features.append(feature)
            offset += len(pred)
        assert offset == len(data) and max_delta < 0.001
        model.load_state_dict(snapshot["head"], strict=False)
        offset = 0
        for feature in features:
            predicted[offset:offset+len(feature)] = head(model, feature).cpu().numpy()
            offset += len(feature)
    if cli.compare_samplers:
        with torch.inference_mode():
            model.load_state_dict(alternative["head"], strict=False)
            other = torch.cat([head(model, f) for f in features]).cpu().numpy().reshape(truth.shape)
        poses = {f"historical_{epoch}": predicted.reshape(truth.shape), f"exhaust_{epoch}": other}
    else:
        poses = {"formal_50": archived, f"replay_{epoch}": predicted.reshape(truth.shape)}
    truth = truth.astype(np.float64)
    seq_subject = np.asarray([key[1] for key in expected])
    fields = ("subject", "n_frames", "root_origin", "relative_pose_origin", "mpjpe_mm", "root_error_mm", "root_x_bias_mm")
    rows = []
    for root_id, relative_id in product(poses, repeat=2):
        root = poses[root_id][..., :1, :].astype(np.float64)
        relative = poses[relative_id].astype(np.float64) - poses[relative_id][..., :1, :]
        error = (root + relative - truth) * 1000
        joint_dist = np.linalg.norm(error, axis=-1)
        for subject in ("ALL", *np.unique(seq_subject)):
            mask = np.ones(len(expected), dtype=bool) if subject == "ALL" else seq_subject == subject
            row = (subject, int(mask.sum()) * truth.shape[1], root_id, relative_id,
                   float(joint_dist[mask].mean()), float(joint_dist[mask, :, 0].mean()),
                   float(error[mask, :, 0, 0].mean()))
            rows.append(row)
            if subject == "ALL":
                print(f"root={root_id} relative={relative_id} MPJPE={row[4]:.3f} "
                      f"root_error={row[5]:.3f} X_bias={row[6]:.3f}", flush=True)
    m00, m01, m10, m11 = (row[4] for row in rows if row[0] == "ALL")
    root_effect = ((m00 - m10) + (m01 - m11)) / 2
    shape_effect = ((m00 - m01) + (m10 - m11)) / 2
    assert np.isclose(root_effect + shape_effect, m00 - m11)
    print(f"paired E04 improvement vs {next(iter(poses))} = {m00-m11:+.3f} mm: "
          f"root-only averaged effect = {root_effect:+.3f}, relative-only averaged effect = {shape_effect:+.3f}", flush=True)
    tag = "sampler_root_swap" if cli.compare_samplers else "root_swap"
    out = OUT / f"e04_diagnostic_{tag}_epoch_{epoch:03}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
