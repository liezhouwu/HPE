"""Measure absolute root coordinate shifts in the MM-Fi P3 labels."""
import json

import numpy as np

from summarize_pose_attribution import HERE, write_rows


def main():
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    dataset = (HERE / config["dataset_root"]).resolve()
    manifest = json.loads((HERE / "manifests/full/source_seed_42.json").read_text(encoding="utf-8-sig"))
    actions = tuple(f"A{i:02d}" for i in range(1, 28))
    if tuple(manifest["actions"]) != actions:
        raise ValueError("Unexpected action set in the P3 source manifest")

    roots = {}
    for i in range(1, 41):
        scene, subject = f"E{(i - 1) // 10 + 1:02d}", f"S{i:02d}"
        recordings = []
        for action in actions:
            path = dataset / scene / subject / action / "ground_truth.npy"
            truth = np.load(path, allow_pickle=False)
            if truth.shape != (297, 17, 3) or not np.isfinite(truth[:, 0]).all():
                raise ValueError(f"Invalid P3 root labels in {path}")
            recordings.append(truth[:, 0])
        roots[subject] = np.stack(recordings).astype(np.float64) * 1000

    subjects = tuple(roots)
    splits = []
    for i in range(4):
        target = subjects[10 * i:10 * (i + 1)]
        others = tuple(subject for subject in subjects if subject not in target)
        splits.append(("all_other_rooms", f"E{i + 1:02d}", others, target))
    splits.append(("seed_42_source_train", "E04", manifest["train_subjects"], splits[-1][3]))
    rows = []
    for reference, target_room, source_subjects, target_subjects in splits:
        source = np.stack([roots[s] for s in source_subjects])
        target = np.stack([roots[s] for s in target_subjects])
        differences = target.mean((0, 1, 2)) - source.mean((0, 1, 2))
        source_x, target_x = source[..., 0], target[..., 0]
        action_dx = target_x.mean((0, 2)) - source_x.mean((0, 2))
        rows.append((reference, target_room, len(source_subjects), len(target_subjects),
                     source_x.mean(), target_x.mean(), *differences,
                     (target_x > np.quantile(source_x, 0.95)).mean(),
                     action_dx.min(), action_dx.max(), (action_dx > 0).sum(),
                     target_x[:, :, 0].mean() - source_x[:, :, 0].mean()))
    output = HERE / "attribution/room_root_label_shift.csv"
    write_rows(output, ("reference", "target_room", "source_subjects", "target_subjects",
                        "source_root_x_mean_mm", "target_root_x_mean_mm", "root_x_shift_mm",
                        "root_y_shift_mm", "root_z_shift_mm", "target_x_above_source_p95_fraction",
                        "min_action_root_x_shift_mm", "max_action_root_x_shift_mm", "actions_with_positive_x_shift",
                        "first_frame_root_x_shift_mm"), rows)
    print(output)


if __name__ == "__main__":
    main()
