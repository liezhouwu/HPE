"""Continue seed 43/44 S31 adaptation to 10 epochs without changing the 5-epoch runs."""
from argparse import ArgumentParser
import csv
import msvcrt
import shutil

import torch

import run_official_p3_seeds as multi


dt = multi.dt
OUT = multi.OUT.with_name("official_p3_multiseed_adapt10")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def extend_branch(args, original, before):
    base = dt.checkpoint_root(args)
    parent = original / "best.pt"
    selected = dt.require_checkpoint(parent, args, "train")
    expected_parent = dict(path=str(parent), epoch=int(before["pose_epoch"]))
    if selected["epoch"] != expected_parent["epoch"] or selected["model_selection"]["selection"] != args.selection_tag:
        raise ValueError(f"Selected checkpoint disagrees with the 5-epoch summary: {parent}")

    adapt_dir = f"adapt_{args.adapt_shot}"
    last = base / adapt_dir / "last.pt"
    old = dt.require_checkpoint(original / adapt_dir / "last.pt", args, "adapt")
    if old["epoch"] != 5 or old["recipe"]["adapt_epochs"] != 5 or old["parent"] != expected_parent:
        raise ValueError(f"Expected the completed 5-epoch adaptation for {parent}")
    # Adaptation uses fixed-LR SGD; extending its horizon does not change epochs 1–5.
    recipe = old["recipe"] | {"adapt_epochs": 10}
    last.parent.mkdir(parents=True, exist_ok=True)
    if not (base / "best.pt").exists():
        shutil.copy2(parent, base / "best.pt")
    if not last.is_file():
        dt.atomic_save(last, old | {"recipe": recipe}, checkpoint=True)
    state = dt.load_checkpoint(last)
    if (state["phase"] != "adapt" or state["parent"] != expected_parent or state["recipe"] != recipe
            or not 5 <= state["epoch"] <= 10 or state["rows"][:5] != old["rows"]):
        raise ValueError(f"Unexpected adaptation lineage: {last}")
    del selected, old
    args.adapt_epochs, args.resume = 10, True
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    if state["epoch"] < 10 or not dt.adaptation_path(args).is_file():
        dt.train_stage(args, "adapt")
    del state
    final = dt.require_checkpoint(dt.adaptation_path(args), args, "adapt")
    if final["epoch"] != 10 or final["parent"] != expected_parent or final["recipe"] != recipe:
        raise ValueError(f"Unexpected final checkpoint: {dt.adaptation_path(args)}")
    del final

    name = f"s31_adapt_{args.adapt_shot}_{args.selection_tag}_seed_{args.seed}"
    archive = args.work / "results" / args.source_train_shot / f"{name}.npz"
    metrics = archive.with_suffix(".csv")
    if not archive.is_file() or not metrics.is_file():
        metrics = dt.predict_target(args, "s31_adapt").with_suffix(".csv")
    _, rows = read_rows(metrics)
    overall, = (row for row in rows if row["row_type"] == "overall")
    if overall["n_frames"] != before["n_frames"]:
        raise ValueError(f"The 5- and 10-epoch evaluations have different frame counts: {metrics}")
    return before | dict(mpjpe_mm=overall["mpjpe"], pa_mpjpe_mm=overall["pa_mpjpe"],
                         metrics_csv=metrics.relative_to(args.work.parent).as_posix())


def run_seed(seed, shot):
    original, work = multi.OUT / f"seed_{seed}", OUT / f"seed_{seed}"
    fields, baseline = read_rows(original / f"summary_seed_{seed}_adapt_{shot}.csv")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        rows = []
        for before in baseline:
            selection = before["selection"]
            args = multi.arguments(seed, shot, work / selection, False)
            args.selection_tag = selection
            source_args = multi.arguments(seed, shot, original / selection, False)
            if before["setting"] == "s31_adapt":
                rows.append(extend_branch(args, dt.checkpoint_root(source_args), before))
            else:
                # These two evaluations use the unchanged selected source model.
                metrics = (original / before["metrics_csv"]).resolve()
                rows.append(before | {"metrics_csv": f"../../{multi.OUT.name}/seed_{seed}/{metrics.relative_to(original).as_posix()}"})
        summary = work / f"summary_seed_{seed}_adapt10_{shot}.csv"
        multi.write_score_table(summary, fields, ([row[key] for key in fields] for row in rows))
    print(f"seed={seed} saved comparison: {summary}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(43, 44), default=(43, 44))
    parser.add_argument("--adapt-shot", choices=dt.SHOT_FRAME_COUNTS, default="full")
    cli = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    for seed in cli.seeds:
        run_seed(seed, cli.adapt_shot)


if __name__ == "__main__":
    main()
