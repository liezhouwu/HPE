"""Score identical pose checkpoints for both epoch-2 pretraining sampler arms."""
from argparse import ArgumentParser
import csv
import json
import msvcrt
import sys

import numpy as np
import torch

import probe_official_pose_trajectory as replay
from probe_pretrain_epoch2_sampler import CHECKPOINT, OUT
from summarize_official_p3_selection import s31_selected

sys.path.insert(0, str(replay.runner.HERE.parents[1]))
from evaluate.mmfi_evaluation import evaluate_predictions_mm


class TargetScores:
    def __init__(self, args, output):
        self.args = args
        self.output = output
        self.rows = {}
        self.subject_rows = {}
        self.features = None
        snapshots = sorted(output.glob("epoch_*.pt"))
        if len(snapshots) < 2:
            return
        previous_epochs = [int(path.stem.split("_")[1]) for path in snapshots[:-1]]
        for name in ("e04_diagnostic.csv", "e04_diagnostic_by_subject.csv"):
            with (output / name).open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    epoch = int(row["epoch"])
                    if epoch not in previous_epochs:
                        continue
                    if "subject" in row:
                        metrics = (float(row[key]) for key in replay.SCORE_FIELDS[2:])
                        self.subject_rows.setdefault(epoch, []).append((row["subject"], int(row["n_frames"]), *metrics))
                    else:
                        self.rows[epoch] = {key: (epoch if key == "epoch" else float(row[key])) for key in replay.SCORE_FIELDS}
        assert list(self.rows) == list(self.subject_rows) == previous_epochs
        for detail in self.subject_rows.values():
            assert tuple(row[0] for row in detail) == replay.dt.ADAPT_SUBJECTS + replay.dt.TARGET_SUBJECTS

    @torch.inference_mode()
    def __call__(self, model, epoch, source_mse):
        dt = replay.dt
        rng = dt.rng_state()
        precision = torch.backends.cuda.matmul.fp32_precision
        try:
            model.eval()
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            if self.features is None:
                data = dt.DTPoseFrames(self.args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS,
                                       mode="predict")
                loader = dt.make_loader(self.args, data)
                features = []
                direct_predictions = []
                for batch in loader:
                    direct, pooled = model(batch["csi"].cuda())
                    features.append(pooled)
                    direct_predictions.append(direct.cpu().numpy())
                self.truth = np.stack([np.load(s[3] / "ground_truth.npy", allow_pickle=False)
                                       for s in data.sequences])
                self.subjects = [s[1] for s in data.sequences]
                assert self.truth.shape == (270, 297, 17, 3) and sum(map(len, features)) == 80190
                archived = np.concatenate(direct_predictions).reshape(self.truth.shape)
                self.features = replay.group_e04_head_batches(model, features, archived)
            pred = torch.cat([replay.head(model, f) for f in self.features]).cpu().numpy().reshape(self.truth.shape)
        finally:
            torch.backends.cuda.matmul.fp32_precision = precision
            model.train()
            dt.restore_rng(rng)
        detail = replay.subject_scores(pred, self.truth, self.subjects, evaluate_predictions_mm)
        self.subject_rows[epoch] = detail
        metrics = replay.SCORE_FIELDS[2:]
        overall = np.average([row[2:] for row in detail], axis=0, weights=[row[1] for row in detail]).tolist()
        assert np.isfinite(overall).all()
        self.rows[epoch] = dict(zip(replay.SCORE_FIELDS, (epoch, source_mse, *overall)))
        replay.write_score_table(self.output / "e04_diagnostic.csv", replay.SCORE_FIELDS,
                                 (row.values() for row in self.rows.values()))
        replay.write_score_table(self.output / "e04_diagnostic_by_subject.csv", ("epoch", "subject", "n_frames", *metrics),
                                 ((e, *row) for e, rows in self.subject_rows.items() for row in rows))
        by_subject = {(e, row[0]): dict(zip(metrics, row[2:])) for e, rows in self.subject_rows.items() for row in rows}
        best = min(self.rows.values(), key=lambda row: (row["mpjpe_mm"], row["epoch"]))
        final = self.rows.get(self.args.epochs)
        self.summary = dict(diagnostic_only=True, planned_epochs=list(replay.EPOCHS), scored_epochs=list(self.rows),
                            frames=80190, fixed_final_epoch=final, best_e04_so_far=best,
                            s31_selected_s32_s40=s31_selected(by_subject, self.rows),
                            complete=tuple(self.rows) == replay.EPOCHS)
        dt.atomic_save(self.output / "e04_selection_live.json", self.summary)
        print(f"E04_DIAGNOSTIC arm={self.output.name} epoch={epoch} MPJPE={overall[0]:.3f} PA={overall[1]:.3f} "
              f"best_epoch={best['epoch']} best_MPJPE={best['mpjpe_mm']:.3f} "
              f"scored={len(self.rows)}/{len(replay.EPOCHS)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="check both source feature caches and training guards")
    cli = parser.parse_args()
    torch.set_num_threads(1)
    args = replay.load_args()
    assert args.epochs == replay.EPOCHS[-1]
    output = OUT / "pose_e04_selection"
    output.mkdir(exist_ok=True)
    comparison = output / "comparison.json"
    with (output / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        results = {}
        for arm in ("legacy", "exhaust"):
            prior = replay.dt.load_checkpoint(OUT / arm / CHECKPOINT)
            assert (prior["epoch"], prior["micro_steps"], prior["updates"], prior["overflow_skips"]) == (2, 1872, 117, 0)
            assert (prior["recipe"].get("epoch_iterator") == "exhaust") == (arm == "exhaust")
            path = output / arm
            summary_path = path / "e04_selection_live.json"
            if not cli.smoke and summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary["complete"] and (path / "epoch_050.pt").is_file():
                    results[arm] = summary
                    continue
            scorer = TargetScores(args, path)
            print(f"POSE_SELECTION arm={arm} frozen_pretrain_epoch=2 sampler=exhaust", flush=True)
            replay.train(args, cli.smoke, True, out=path, prior=prior, on_snapshot=scorer)
            if not cli.smoke:
                assert scorer.summary["complete"]
                results[arm] = scorer.summary
        if not cli.smoke:
            replay.dt.atomic_save(comparison, dict(diagnostic_only=True, pretrain_epoch=2,
                                                    pose_sampler="exhaust", arms=results))
            print(f"POSE_SELECTION complete output={comparison}", flush=True)


if __name__ == "__main__":
    main()
