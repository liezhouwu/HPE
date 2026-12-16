"""Finalize the E04 sampler/selection diagnostic after both arms finish."""
import csv
import math

import numpy as np
import torch

from probe_official_pose_trajectory import EPOCHS, OUT, RUN, dt
from summarize_pose_attribution import archived_overall


def load_scores(path, epochs):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [dict(epoch=int(r["epoch"]), **{k: float(r[k]) for k in (
            "mpjpe_mm", "pa_mpjpe_mm", "root_error_mm", "root_x_bias_mm", "source_train_mse")})
                for r in csv.DictReader(f)]
    if sorted(r["epoch"] for r in rows) != list(epochs) or not all(
            math.isfinite(v) for r in rows for v in r.values()):
        raise ValueError(f"Incomplete, duplicate or invalid E04 trajectory: {path}")
    return {r["epoch"]: r for r in rows}


def contrast(historical, exhausted):
    def selected(scores, epochs):
        return min((scores[e] for e in epochs), key=lambda r: (r["mpjpe_mm"], r["epoch"]))

    old_final, new_final = historical[50], exhausted[50]
    old_best = selected(historical, EPOCHS)
    new_best = selected(exhausted, EPOCHS)
    new_all = selected(exhausted, range(1, 51))
    return dict(
        historical_fixed=old_final, historical_hindsight_11=old_best,
        exhaust_fixed=new_final, exhaust_hindsight_11=new_best, exhaust_hindsight_50=new_all,
        sampler_at_fixed_final_improvement_mm=old_final["mpjpe_mm"] - new_final["mpjpe_mm"],
        sampler_at_hindsight_11_improvement_mm=old_best["mpjpe_mm"] - new_best["mpjpe_mm"],
        historical_hindsight_11_improvement_mm=old_final["mpjpe_mm"] - old_best["mpjpe_mm"],
        exhaust_hindsight_11_improvement_mm=new_final["mpjpe_mm"] - new_best["mpjpe_mm"],
        exhaust_hindsight_50_improvement_mm=new_final["mpjpe_mm"] - new_all["mpjpe_mm"],
        exhaust_extra_gain_from_50_vs_11_mm=new_best["mpjpe_mm"] - new_all["mpjpe_mm"],
        exhaust_fixed_gap_to_330_mm=new_final["mpjpe_mm"] - 330,
        exhaust_hindsight_50_gap_to_330_mm=new_all["mpjpe_mm"] - 330,
    )


def trajectory_diagnostic(scores, epochs):
    rows = [scores[e] for e in epochs]
    if len(rows) < 2 or len({r["epoch"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct trajectory epochs")
    best = {key: min(rows, key=lambda r: (r[key], r["epoch"])) for key in (
        "mpjpe_mm", "pa_mpjpe_mm", "source_train_mse")}
    post1 = [r for r in rows if r["epoch"] != 1]
    contrasts = ("pa_mpjpe_mm", "source_train_mse", "root_error_mm", "root_x_bias_mm")
    x = np.array([r["mpjpe_mm"] for r in post1])
    corr = {}
    for key in contrasts:
        y = np.array([r[key] for r in post1])
        corr[key] = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 3 and np.ptp(x) and np.ptp(y) else None
    return dict(n_epochs=len(rows), best_by_metric=best,
                post_epoch_1_n=len(post1), post_epoch_1_pearson_with_mpjpe=corr)


def s31_selected(scores, epochs, metrics=("mpjpe_mm", "pa_mpjpe_mm")):
    """Diagnostic only: one labeled E04 subject selects, the other nine are held out."""
    selection_subject, = dt.ADAPT_SUBJECTS
    epoch = min(epochs, key=lambda e: (scores[e, selection_subject]["mpjpe_mm"], e))
    held_out = dt.TARGET_SUBJECTS
    return dict(epoch=epoch, selection_subject=selection_subject, test_subjects=list(held_out),
                test_frames=8019 * len(held_out), selection_mpjpe_mm=scores[epoch, selection_subject]["mpjpe_mm"],
                **{k: sum(scores[epoch, s][k] for s in held_out) / len(held_out) for k in metrics})


def per_subject_summary(path, exhausted, archive_path):
    subjects = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    keys = ("mpjpe_mm", "pa_mpjpe_mm")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    scores = {(int(r["epoch"]), r["subject"]): {k: float(r[k]) for k in keys} for r in rows}
    if (len(rows) != 50 * len(subjects) or
            scores.keys() != {(e, s) for e in exhausted for s in subjects} or
            any(int(r["n_frames"]) != 8019 for r in rows)):
        raise ValueError("Invalid E04 per-subject coverage")
    for e in exhausted:
        for k in keys:
            if not math.isclose(sum(scores[e, s][k] for s in subjects) / len(subjects),
                                exhausted[e][k], rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Per-subject metric does not aggregate to the epoch {e} score: {k}")
    with archive_path.open(encoding="utf-8-sig", newline="") as f:
        old = {r["subject"]: float(r["mpjpe"]) for r in csv.DictReader(f) if r["row_type"] == "subject"}
    if old.keys() != set(subjects):
        raise ValueError("Historical endpoint does not cover all E04 subjects")
    delta = {s: old[s] - scores[50, s]["mpjpe_mm"] for s in subjects}

    # Target-label diagnostic only: choose a single epoch using the other nine E04 subjects.
    def leave_one_out(epochs):
        held_out_epochs = {s: min(epochs, key=lambda e: (
            sum(scores[e, j]["mpjpe_mm"] for j in subjects if j != s), e)) for s in subjects}
        return dict(epochs_by_held_out_subject=held_out_epochs, **{
            k: sum(scores[e, s][k] for s, e in held_out_epochs.items()) / len(subjects) for k in keys})

    return dict(fixed_50_sampler_gain_by_subject_mm=delta,
                fixed_50_sampler_improved_subjects=sum(value > 0 for value in delta.values()),
                e04_other_nine_selected_11=leave_one_out(EPOCHS),
                e04_other_nine_selected_50=leave_one_out(range(1, 51)),
                s31_diagnostic_selected_11=s31_selected(scores, EPOCHS),
                s31_diagnostic_selected_50=s31_selected(scores, range(1, 51)),
                s32_s40_fixed_50={k: sum(scores[50, s][k] for s in dt.TARGET_SUBJECTS) / len(dt.TARGET_SUBJECTS)
                                 for k in keys})


def main():
    torch.set_num_threads(1)
    alternative = OUT.with_name(OUT.name + "_exhaust")
    historical = load_scores(OUT / "e04_diagnostic.csv", EPOCHS)
    exhausted = load_scores(alternative / "e04_diagnostic.csv", range(1, 51))
    official = archived_overall(RUN / "results/full/e04_all_seed_42.npz")
    if int(official["n_frames"]) != 80190:
        raise ValueError("Formal E04 archive is not the full 270-sequence split")
    endpoint_delta = {k: historical[50][f"{k}_mm"] - float(official[k]) for k in ("mpjpe", "pa_mpjpe")}
    if max(map(abs, endpoint_delta.values())) > 0.1:
        raise ValueError(f"Historical replay does not match the formal run: {endpoint_delta}")
    first_old, first_new = (dt.load_checkpoint(a / "epoch_001.pt")["head"] for a in (OUT, alternative))
    if first_old.keys() != first_new.keys() or not first_old:
        raise ValueError("Epoch 1 checkpoint schemas differ")
    first_delta = max((first_old[k] - first_new[k]).abs().max().item() for k in first_old)
    summary = dict(diagnostic_only=True, n_frames=80190, common_hindsight_epochs=list(EPOCHS),
                   control_endpoint_delta_mm=endpoint_delta, first_epoch_head_max_abs_delta=first_delta,
                   first_epoch_head_bitwise_equal=all(torch.equal(first_old[k], first_new[k]) for k in first_old),
                   **contrast(historical, exhausted),
                   historical_trajectory=trajectory_diagnostic(historical, EPOCHS),
                   exhaust_trajectory_common=trajectory_diagnostic(exhausted, EPOCHS),
                   exhaust_trajectory_all=trajectory_diagnostic(exhausted, range(1, 51)),
                   **per_subject_summary(alternative / "e04_diagnostic_by_subject.csv", exhausted,
                                         RUN / "results/full/e04_all_seed_42.csv"))
    dt.atomic_save(alternative / "e04_sampler_selection_comparison.json", summary)
    for key, value in summary.items():
        if key.endswith("_mm") or isinstance(value, dict) or key.startswith("first_epoch_"):
            print(f"E04_SAMPLER_SELECTION {key}={value}")


if __name__ == "__main__":
    main()
