"""Summarize the fixed-epoch E04 attribution runs using archived predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_predictions(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        predictions = archive["predictions"]
        metadata = json.loads(archive["metadata"].item())
    actual = [(m["scene"], m["subject"], m["action"]) for m in metadata]
    if (len(actual) != len(expected) or set(actual) != set(expected)
            or predictions.shape != (len(expected), 297, 17, 3)):
        raise ValueError(f"Unexpected E04 split in {path}")
    indexes = {sequence: i for i, sequence in enumerate(actual)}
    return predictions[[indexes[sequence] for sequence in expected]]


def within_recording_correlation(predicted_x, true_x):
    pred = predicted_x - predicted_x.mean(axis=1, keepdims=True)
    true = true_x - true_x.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(pred.ravel()) * np.linalg.norm(true.ravel())
    return float((pred * true).sum() / denominator) if denominator > 0 else float("nan")


def archived_overall(path):
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        overall, = [row for row in csv.DictReader(stream) if row["row_type"] == "overall"]
    return overall


def s31_calibration_rows(results, expected, gt):
    e04 = results / "e04_all_seed_42.npz"
    zero_label = results / "zero_label_seed_42.npz"
    adapted = results / "s31_adapt_full_seed_42.npz"
    split = 27
    baseline = load_predictions(e04, expected)
    held_out = load_predictions(zero_label, expected[split:])
    if not np.array_equal(baseline[split:], held_out):
        raise ValueError("E04 full and zero-label predictions differ on S32-S40")
    s31_errors = baseline[:split].astype(np.float64) * 1000 - gt[:split]
    errors = held_out.astype(np.float64) * 1000 - gt[split:]
    root_bias = s31_errors[:, :, 0].mean(axis=(0, 1))
    joint_x_bias = np.array([s31_errors[..., 0].mean(), 0.0, 0.0])
    adapted_errors = load_predictions(adapted, expected[split:]).astype(np.float64) * 1000 - gt[split:]
    baseline_pa = float(archived_overall(zero_label)["pa_mpjpe"])
    variant_errors = (
        ("zero_label", errors, baseline_pa, np.zeros(3)),
        ("S31_mean_joint_x", errors - joint_x_bias, baseline_pa, -joint_x_bias),
        ("S31_mean_root_xyz", errors - root_bias, baseline_pa, -root_bias),
        ("S31_pose_finetune", adapted_errors, float(archived_overall(adapted)["pa_mpjpe"]), None),
    )
    test_subjects = np.array([sequence[1] for sequence in expected[split:]])
    subject_masks = [test_subjects == subject for subject in sorted(set(test_subjects))]
    baseline_distances = np.linalg.norm(errors, axis=-1)
    rows = []
    for variant, residual, pa, offset in variant_errors:
        distances = np.linalg.norm(residual, axis=-1)
        root_residual = residual[:, :, 0]
        translation = tuple(offset) if offset is not None else (None,) * 3
        gains = [float(baseline_distances[mask].mean() - distances[mask].mean()) for mask in subject_masks]
        rows.append((variant, float(distances.mean()), pa, float(distances[:, :, 0].mean()),
                     float(root_residual[..., 0].mean()), *translation,
                     sum(gain > 0 for gain in gains), min(gains), max(gains)))
    return rows




def s31_root_translation(errors, expected):
    """Fit only on S31 and report the same checkpoint before/after correction on S32-S40."""
    subjects = np.array([sequence[1] for sequence in expected])
    s31 = subjects == "S31"
    if s31.sum() != 27 or len(subjects) != 270:
        raise ValueError("The S31 translation comparison requires the full E04 sequence list")
    offset = -errors[s31, :, 0].mean(axis=(0, 1))
    test = errors[~s31]
    raw = np.linalg.norm(test, axis=-1)
    translated = np.linalg.norm(test + offset, axis=-1)
    gains = []
    for subject in sorted(set(subjects[~s31])):
        mask = subjects[~s31] == subject
        gains.append(float(raw[mask].mean() - translated[mask].mean()))
    return (int((~s31).sum() * errors.shape[1]), *offset,
            float(raw.mean()), float(translated.mean()), float(raw.mean() - translated.mean()),
            float(raw[..., 0].mean()), float(translated[..., 0].mean()),
            sum(gain > 0 for gain in gains), min(gains), max(gains))


def centroid_error_components(errors):
    """Decompose mean squared joint error into three additive terms."""
    frame_centroid_error = errors.mean(axis=-2)
    global_centroid_bias = frame_centroid_error.mean(axis=(0, 1))
    frame_centroid_variation = frame_centroid_error - global_centroid_bias
    centered_pose_error = errors - frame_centroid_error[..., None, :]
    fixed_mse = float(np.square(global_centroid_bias).sum())
    time_varying_mse = float(np.square(frame_centroid_variation).sum(axis=-1).mean())
    centered_pose_mse = float(np.square(centered_pose_error).sum(axis=-1).mean())
    total_mse = fixed_mse + time_varying_mse + centered_pose_mse
    return (*global_centroid_bias, total_mse, fixed_mse, time_varying_mse, centered_pose_mse)


def measure(path, expected, gt):
    predictions = load_predictions(path, expected).astype(np.float64) * 1000
    errors = predictions - gt
    root_errors = errors[:, :, 0]
    root_x_bias = float(root_errors[:, :, 0].mean())
    root_mse = float(np.square(root_errors).sum(axis=-1).mean())
    joint_distance = np.linalg.norm(errors, axis=-1)
    mpjpe = float(joint_distance.mean())
    overall = archived_overall(path)
    if not np.isclose(mpjpe, float(overall["mpjpe"]), atol=0.02, rtol=0):
        raise ValueError(f"Archived MPJPE differs from recomputed MPJPE in {path}")
    scores = (mpjpe, float(overall["pa_mpjpe"]), float(joint_distance[:, :, 0].mean()), root_x_bias)
    predicted_x, true_x = predictions[:, :, 0, 0], gt[:, :, 0, 0]
    # E04 labels determine this offset. The corrected score is a diagnostic only.
    corrected_x = errors[:, :, :, 0] - errors[:, :, :, 0].mean()
    corrected_mpjpe = float(np.sqrt(corrected_x ** 2 + np.square(errors[:, :, :, 1:]).sum(axis=-1)).mean())
    root_aligned = np.linalg.norm(errors - root_errors[:, :, None], axis=-1)
    diagnostic = (root_x_bias ** 2 / root_mse if root_mse else 0.0,
                  float(predicted_x.std()), float(true_x.std()),
                  within_recording_correlation(predicted_x, true_x), corrected_mpjpe,
                  float(root_aligned.mean()), *centroid_error_components(errors))
    root_distance = joint_distance[:, :, 0]
    subjects = np.array([sequence[1] for sequence in expected])
    subject_scores = []
    for subject in sorted(set(subjects)):
        mask = subjects == subject
        bias = root_errors[mask].mean(axis=(0, 1))
        subject_scores.append((subject, int(mask.sum()), float(joint_distance[mask].mean()),
                               float(root_distance[mask].mean()), *bias,
                               float(root_aligned[mask].mean())))
    return scores, diagnostic, subject_scores, s31_root_translation(errors, expected)


def write_rows(output, fields, rows):
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    temporary.replace(output)


def paired_contrasts(rows, subject_rows):
    overall = {(variant, epoch): metrics for variant, epoch, *metrics in rows}
    subjects = {}
    for variant, epoch, subject, _, mpjpe, *_ in subject_rows:
        subjects.setdefault((variant, epoch), {})[subject] = mpjpe
    comparisons = [("pose_sampling", ("sequence_24", 30), ("global_24_pose50", 30))]
    for epoch in (30, 50):
        reference = ("global_24_pose50", epoch)
        comparisons.append(("source_subject_count", reference, ("global_30_pose50", epoch)))
        comparisons.append(("pretraining_schedule", reference, ("global_24_pretrain100", epoch)))
    comparisons.append(("source_subject_count_matched_batches", ("global_24_pose50", 50),
                        ("global_30_pose50", 40)))
    for variant in ("global_24_pose50", "global_30_pose50", "global_24_pretrain100"):
        comparisons.append(("pose_training_length", (variant, 30), (variant, 50)))
    for factor, reference, candidate in comparisons:
        if reference not in overall or candidate not in overall:
            continue
        if subjects[reference].keys() != subjects[candidate].keys():
            raise ValueError(f"Paired E04 subjects differ for {reference} and {candidate}")
        deltas = [score - base for base, score in zip(overall[reference], overall[candidate], strict=True)]
        subject_deltas = [subjects[candidate][subject] - baseline
                          for subject, baseline in subjects[reference].items()]
        yield (factor, *reference, *candidate, *deltas,
               sum(delta < 0 for delta in subject_deltas), min(subject_deltas), max(subject_deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-models", action="store_true", help="also read existing MetaFi++ and HPE-Li++ archives")
    args = parser.parse_args()
    opts = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    dataset_root = HERE / opts["dataset_root"]
    results = Path("results/full")
    cases = [("sequence_24", 30, HERE / results / "e04_all_seed_42.npz")]
    location = HERE / "attribution"
    evaluation_epochs = {
        "global_24_pose50": (30, 50),
        "global_30_pose50": (30, 40, 50),
        "global_24_pretrain100": (30, 50),
    }
    for variant, epochs in evaluation_epochs.items():
        for epoch in epochs:
            path = location / variant / results / f"e04_all_epoch_{epoch:03d}_seed_42.npz"
            if path.is_file() and path.with_suffix(".csv").is_file():
                cases.append((variant, epoch, path))
    fields = ("variant", "epoch", "mpjpe_mm", "pa_mpjpe_mm", "root_error_mm", "root_x_bias_mm")
    expected = [("E04", f"S{s:02d}", f"A{a:02d}") for s in range(31, 41) for a in range(1, 28)]
    gt = np.stack([np.load(dataset_root.joinpath(*sequence, "ground_truth.npy"), allow_pickle=False)
                   for sequence in expected]).astype(np.float64) * 1000
    rows = []
    root_rows = []
    subject_rows = []
    s31_rows = []
    for variant, epoch, path in cases:
        scores, diagnostic, subject_scores, calibration = measure(path, expected, gt)
        s31_rows.append((variant, epoch, *calibration))
        subject_rows.extend((variant, epoch, *row) for row in subject_scores)
        rows.append((variant, epoch, *scores))
        root_rows.append((f"DT-Pose/{variant}_epoch_{epoch}", *scores, *diagnostic))
    location.mkdir(exist_ok=True)
    write_rows(location / "e04_attribution.csv", fields, rows)
    write_rows(location / "e04_subject_attribution.csv",
               ("variant", "epoch", "subject", "recordings", "mpjpe_mm", "root_error_mm",
                "root_x_bias_mm", "root_y_bias_mm", "root_z_bias_mm", "root_aligned_mpjpe_mm"),
               subject_rows)
    write_rows(location / "e04_paired_contrasts.csv",
               ("factor", "reference", "reference_epoch", "candidate", "candidate_epoch",
                *(f"delta_{field}" for field in fields[2:]), "subjects_with_lower_mpjpe",
                "min_subject_delta_mpjpe_mm", "max_subject_delta_mpjpe_mm"),
               paired_contrasts(rows, subject_rows))
    write_rows(location / "e04_attribution_s31_translation.csv",
               ("variant", "epoch", "n_test_frames", "offset_x_mm", "offset_y_mm", "offset_z_mm",
                "raw_mpjpe_mm", "translated_mpjpe_mm", "mpjpe_gain_mm",
                "raw_root_error_mm", "translated_root_error_mm", "subjects_improved",
                "min_subject_mpjpe_gain_mm", "max_subject_mpjpe_gain_mm"), s31_rows)
    diagnostics = ("root_x_mean_bias_squared_share", "root_x_pred_std_mm", "root_x_gt_std_mm",
                   "root_x_within_recording_r", "oracle_no_mean_joint_x_bias_mpjpe_mm",
                   "oracle_root_aligned_mpjpe_mm", "centroid_bias_x_mm", "centroid_bias_y_mm",
                   "centroid_bias_z_mm", "pose_mse_mm2", "fixed_centroid_bias_mse_mm2",
                   "varying_centroid_translation_mse_mm2", "centered_pose_mse_mm2")
    if args.compare_models:
        for model, prefix in (("MetaFi++", ""), ("HPE-Li++", ""), ("HPE-Li++", "fullsource_")):
            for seed in (42, 43, 44):
                path = HERE.parents[1] / model / "my_work" / "results" / f"e04_all_{prefix}seed_{seed}.npz"
                scores, diagnostic, _, _ = measure(path, expected, gt)
                root_rows.append((f"{model}/{prefix}seed_{seed}", *scores, *diagnostic))
        write_rows(location / "s31_translation_diagnostic.csv",
                   ("variant", *fields[2:], "translation_x_mm", "translation_y_mm", "translation_z_mm",
                    "subjects_improved", "min_subject_mpjpe_gain_mm", "max_subject_mpjpe_gain_mm"),
                   s31_calibration_rows(HERE / results, expected, gt))
    filename = "e04_root_cross_model.csv" if args.compare_models else "e04_root_diagnostic.csv"
    write_rows(location / filename, ("run", *fields[2:], *diagnostics), root_rows)
    print(",".join(fields))
    for variant, epoch, *metrics in rows:
        print(f"{variant},{epoch}," + ",".join(f"{value:.2f}" for value in metrics))


if __name__ == "__main__":
    main()
