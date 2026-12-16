"""Audit E04 coverage, scoring and localization of the completed official-profile run."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from summarize_pose_attribution import (HERE, archived_overall, load_predictions, measure,
                                         write_rows)

RUN = HERE / "official_p3_fp16_pretrain_run"
OFFICIAL = HERE.parent / "official_code"


def check_inference(path, expected, truth, dataset):
    from argparse import Namespace
    from importlib.util import module_from_spec, spec_from_file_location

    import torch
    import run_official_p3 as runner

    sys.path.insert(0, str(OFFICIAL))
    # Only repair the undefined name in memory; use upstream forward and metric code.
    model_path = OFFICIAL / "model/model.py"
    spec = spec_from_file_location("official_dt_pose_model", model_path)
    model_impl = module_from_spec(spec)
    text = model_path.read_text(encoding="utf-8")
    assert text.count("self.adj_matrix.to(feature.device)") == 1
    exec(compile(text.replace("self.adj_matrix.to(feature.device)", "self.adj_matrix.to(x.device)"),
                 str(model_path), "exec"), model_impl.__dict__)
    metric = runner.load_reference("official_dt_pose_metrics", OFFICIAL / "utils.py")
    setup = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    checkpoint = runner.dt.load_checkpoint(RUN / "checkpoints/seed_42/full/best.pt")
    args = Namespace(**setup)
    args.cache_root = str((HERE / args.cache_root).resolve())
    assert checkpoint["epoch"] == 50 and checkpoint["recipe"]["pretrain_autocast_dtype"] == "float16"
    model = model_impl.ViT_Pose_Decoder(model_impl.MAE_Encoder(num_layer=4), token_num=114,
                                       dataset="mmfi-csi").cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    archived = load_predictions(path, expected)
    local = runner.dt.pose_model().cuda().eval()
    local.load_state_dict(checkpoint["state_dict"])
    max_input_delta = max_ref_delta = max_cache_delta = max_archive_delta = 0.0
    with torch.inference_mode():
        for seq in (0, 26, 27, 134, 269):
            action_cache = runner.dt.csi_frames(runner.dt.cache_path(args.cache_root, *expected[seq]))
            for begin, end in ((0, 32), (128, 160), (288, 297)):
                mat = np.stack([runner.SourceFrames.frame(dataset.joinpath(*expected[seq]), i)
                                for i in range(begin, end)])
                cached = action_cache[begin:end].copy()
                x = torch.from_numpy(cached).cuda()
                actual, _ = local(x)
                ref_cache, _ = model(x)
                ref_mat, _ = model(torch.from_numpy(mat).cuda())
                max_input_delta = max(max_input_delta, float(np.max(np.abs(mat - cached))))
                max_ref_delta = max(max_ref_delta, float((ref_cache - actual).abs().max()))
                max_cache_delta = max(max_cache_delta, float((ref_mat - ref_cache).abs().max()))
                max_archive_delta = max(max_archive_delta, float(np.max(np.abs(
                    actual.cpu().numpy() - archived[seq, begin:end]))))
    print(f"UPSTREAM_CHECK 365 frames: input max={max_input_delta:.3g}, "
          f"model delta={max_ref_delta * 1000:.4f} mm, cache delta={max_cache_delta * 1000:.4f} mm, "
          f"archive delta={max_archive_delta * 1000:.4f} mm")
    assert max_input_delta <= 1e-6 and max(max_ref_delta, max_cache_delta, max_archive_delta) < 1e-3
    mpjpe, pa, *_ = metric.calulate_error(archived.reshape(-1, 17, 3), truth.reshape(-1, 17, 3) / 1000,
                                          align=False)
    original = archived_overall(path)
    values = np.asarray([mpjpe.mean(), pa.mean()]) * 1000
    np.testing.assert_allclose(values, [float(original[k]) for k in ("mpjpe", "pa_mpjpe")], atol=0.003, rtol=0)
    print(f"OFFICIAL_METRIC all frames MPJPE={values[0]:.6f} PA={values[1]:.6f} mm")


def root_dynamics(pred, truth):
    """Score changes in predicted root timing while preserving the global mean and shape."""
    root = pred[..., :1, :]
    relative = pred - root
    variants = [("unchanged", root)]
    for mean, axes in (("recording_mean", 1), ("global_mean", (0, 1))):
        averaged = root.mean(axis=axes, keepdims=True)
        x_only = root.copy()
        x_only[..., 0] = averaged[..., 0]
        variants.extend(((mean + "_xyz", averaged), (mean + "_x", x_only)))
    variants.extend((f"per_recording_roll_xyz_{lag}", np.roll(root, lag, axis=1))
                    for lag in (74, 148, 222))
    rows = []
    for name, alternative in variants:
        error = relative + alternative - truth
        joint = np.linalg.norm(error, axis=-1)
        row = (name, len(truth) * truth.shape[1], float(joint.mean()),
               float(joint[..., 0].mean()), float(error[..., 0, 0].mean()))
        rows.append(row)
        print(f"ROOT_DYNAMICS {name} MPJPE={row[2]:.5f} root={row[3]:.5f} Xbias={row[4]:.5f}")
    assert max(abs(r[-1] - rows[0][-1]) for r in rows) < 1e-9
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "official_p3.json").read_text(encoding="utf-8-sig"))
    dataset = Path(config["dataset_root"])
    expected = [("E04", f"S{s}", f"A{a:02}") for s in range(31, 41) for a in range(1, 28)]
    truth = np.stack([np.load(dataset.joinpath(*key, "ground_truth.npy"), allow_pickle=False)
                      for key in expected]).astype(np.float64) * 1000
    path = RUN / "results/full/e04_all_seed_42.npz"
    score, detail, subjects, calibration = measure(path, expected, truth)
    bias_x, bias_y, bias_z, mse, fixed, variable, relative = detail[6:]
    pred = load_predictions(path, expected).astype(np.float64) * 1000
    assert np.isclose(mse, np.mean(np.sum((pred - truth)**2, axis=-1)), rtol=1e-6)
    print(f"GAP_REPRO frames={len(expected)*297} MPJPE={score[0]:.6f} PA={score[1]:.6f} "
          f"root={score[2]:.6f} root_X_bias={score[3]:.3f} gap_vs_330.4={score[0]-330.4:+.3f} mm")
    print(f"X std predicted/true={detail[1]:.2f}/{detail[2]:.2f} mm; within-recording X r={detail[3]:.4f}")
    print(f"MSE components: fixed translation={fixed/mse:.2%}; variable translation={variable/mse:.2%}; "
          f"centered pose={relative/mse:.2%}; global centroid bias XYZ={bias_x:.2f}/{bias_y:.2f}/{bias_z:.2f} mm")
    print(f"E04-label diagnostics only: X bias removed MPJPE={detail[4]:.2f}; "
          f"true-root aligned MPJPE={detail[5]:.2f} mm")
    print(f"S31-label-only calibration on S32-40: XYZ offset={tuple(round(float(x), 2) for x in calibration[1:4])} mm, "
          f"MPJPE={calibration[4]:.2f} -> {calibration[5]:.2f}, improved {calibration[9]}/9 subjects")
    write_rows(HERE / "attribution/official_p3_fp16_e04_root_diagnostic.csv",
               ("subject", "sequences", "mpjpe_mm", "root_error_mm", "root_x_bias_mm", "root_y_bias_mm",
                "root_z_bias_mm", "root_aligned_mpjpe_mm"), subjects)
    dynamics = root_dynamics(pred, truth)
    assert abs(dynamics[0][2] - score[0]) < 1e-6
    write_rows(HERE / "attribution/official_p3_fp16_e04_root_dynamics.csv",
               ("predicted_root_variant", "n_frames", "mpjpe_mm", "root_error_mm", "root_x_bias_mm"), dynamics)
    if args.official_check:
        check_inference(path, expected, truth, dataset)


if __name__ == "__main__":
    main()
