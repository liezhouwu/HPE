"""Evaluate MMFi XYZ prediction archives and export sequence/subject/overall CSV rows."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
try:
    from .mmfi_evaluation import evaluate_predictions_mm
except ImportError:
    from mmfi_evaluation import evaluate_predictions_mm


def evaluate_archive(prediction_file, ground_truth_root, output_csv):
    archive = np.load(prediction_file, allow_pickle=False)
    predictions = archive["predictions"]
    metadata = json.loads(str(archive["metadata"].item()))
    if predictions.ndim != 4 or predictions.shape[1:] != (297, 17, 3):
        raise ValueError("predictions must have shape [N,297,17,3]")
    if predictions.shape[0] == 0:
        raise ValueError("prediction archive contains no sequences")
    if not isinstance(metadata, list) or len(metadata) != len(predictions):
        raise ValueError("metadata list length must match prediction count")
    rows = []
    for pred, item in zip(predictions, metadata):
        gt_path = Path(ground_truth_root) / item["scene"] / item["subject"] / item["action"] / "ground_truth.npy"
        gt = np.load(gt_path)
        mpjpe, pa_mpjpe = evaluate_predictions_mm(pred, gt)
        rows.append({"row_type":"sequence", "setting":item["setting"], "scene":item["scene"],
                     "subject":item["subject"], "action":item["action"], "mpjpe":mpjpe,
                     "pa_mpjpe":pa_mpjpe, "unit":"mm", "n_frames":len(gt)})
    subject_groups = sorted({(r["setting"], r["scene"], r["subject"]) for r in rows})
    for setting, scene, subject in subject_groups:
        group = [r for r in rows if (r["setting"], r["scene"], r["subject"]) == (setting, scene, subject)]
        frame_count = sum(r["n_frames"] for r in group)
        rows.append({"row_type":"subject", "setting":setting, "scene":scene,
                     "subject":subject, "action":"ALL",
                     "mpjpe":sum(r["mpjpe"] * r["n_frames"] for r in group) / frame_count,
                     "pa_mpjpe":sum(r["pa_mpjpe"] * r["n_frames"] for r in group) / frame_count,
                     "unit":"mm", "n_frames":frame_count})
    settings = sorted({r["setting"] for r in rows if r["row_type"] == "sequence"})
    for setting in settings:
        group = [r for r in rows if r["row_type"] == "sequence" and r["setting"] == setting]
        frame_count = sum(r["n_frames"] for r in group)
        rows.append({"row_type":"overall", "setting":setting, "scene":"E04", "subject":"ALL",
                     "action":"ALL",
                     "mpjpe":sum(r["mpjpe"] * r["n_frames"] for r in group) / frame_count,
                     "pa_mpjpe":sum(r["pa_mpjpe"] * r["n_frames"] for r in group) / frame_count,
                     "unit":"mm", "n_frames":frame_count})
    output_csv = Path(output_csv); output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["row_type","setting","scene","subject","action","mpjpe","pa_mpjpe","unit","n_frames"]
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth-root", type=Path, default=Path(r"D:\OUC\summer_vocation\dataset\my_dataset"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_archive(args.predictions, args.ground_truth_root, args.output)

if __name__ == "__main__": main()
