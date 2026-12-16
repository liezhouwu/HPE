"""Compare the saved source-domain choice with hindsight on a fixed E04 checkpoint list."""
import csv
import json
import math

import numpy as np

from summarize_pose_attribution import HERE, measure

EPOCHS = (1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
FIELDS = ("epoch", "source_mpjpe_mm", "source_pa_mpjpe_mm", "e04_mpjpe_mm", "e04_pa_mpjpe_mm",
          "e04_root_error_mm", "e04_root_x_bias_mm")


def main():
    attribution = HERE / "attribution"
    run = attribution / "global_24_pose50"
    source_log = run / "checkpoints/seed_42/full/source_validation.csv"
    with source_log.open(encoding="utf-8-sig", newline="") as stream:
        validation = {int(row["epoch"]): (float(row["val_mpjpe"]), float(row["val_pa_mpjpe"]))
                      for row in csv.DictReader(stream) if math.isfinite(float(row["val_mpjpe"]))}
    if tuple(sorted(validation)) != EPOCHS:
        raise ValueError(f"Unexpected source validation epochs: {sorted(validation)}")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    dataset = HERE / config["dataset_root"]
    expected = [("E04", f"S{s:02d}", f"A{a:02d}") for s in range(31, 41) for a in range(1, 28)]
    gt = np.stack([np.load(dataset.joinpath(*key, "ground_truth.npy"), allow_pickle=False)
                   for key in expected]).astype(np.float64) * 1000
    rows = []
    for epoch in EPOCHS:
        path = run / "results/full" / f"e04_all_epoch_{epoch:03d}_seed_42.npz"
        scores, *_ = measure(path, expected, gt)
        rows.append((epoch, *validation[epoch], *scores))
    source = min(rows, key=lambda row: row[1])
    hindsight = min(rows, key=lambda row: row[3])
    with (attribution / "e04_checkpoint_selection_diagnostic.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    for label, row in (("source_selected", source), ("e04_hindsight_only", hindsight)):
        print(f"{label}: epoch={row[0]} source={row[1]:.2f}/{row[2]:.2f} "
              f"E04={row[3]:.2f}/{row[4]:.2f} root={row[5]:.2f} root_x_bias={row[6]:.2f} mm")
    print(f"observed MPJPE gap due to hindsight choice on these checkpoints: {source[3] - hindsight[3]:.2f} mm")


if __name__ == "__main__":
    main()
