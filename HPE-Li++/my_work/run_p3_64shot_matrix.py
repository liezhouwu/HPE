"""Run the MMFi P3 64-shot experiment matrix serially on one GPU."""
import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "p3_64shot_seeds_42_43_44"
SEEDS = (42, 43, 44)
EVALUATIONS = ("e04_all", "zero_label", "s31_adapt_64shot", "s31_adapt_full")


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    base = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    if base["source_train_shot"] != "64shot" or base["max_batches"] != 0:
        raise ValueError("This matrix requires 64shot source training and max_batches=0")
    state_path = RUN / "status.json"
    completed = json.loads(state_path.read_text(encoding="utf-8"))["completed"] if state_path.exists() else []

    def status(stage, outcome):
        content = {"stage": stage, "outcome": outcome, "completed": completed,
                   "updated": datetime.now().astimezone().isoformat(timespec="seconds")}
        temp = state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(content, indent=2), encoding="utf-8")
        temp.replace(state_path)
        print(f'{content["updated"]} {stage}: {outcome}', flush=True)

    def run(stage, config, outputs, *args):
        if stage in completed:
            if not all(path.is_file() for path in outputs):
                raise FileNotFoundError(f"Missing output from completed stage {stage}: {outputs}")
            return
        status(stage, "running")
        with (RUN / f"{stage}.log").open("a", encoding="utf-8") as log:
            cmd = [sys.executable, "-B", "-u", str(HERE / "reproduce_hpe_li_pp.py"),
                   "--config", str(config), *map(str, args)]
            print(subprocess.list2cmdline(cmd), file=log, flush=True)
            result = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not all(path.is_file() and path.stat().st_size for path in outputs):
            status(stage, "failed")
            raise RuntimeError(f"{stage} exit={result.returncode}; see {RUN / (stage + '.log')}")
        completed.append(stage)
        status(stage, "completed")

    for seed in SEEDS:
        checkpoint_dir = HERE / "checkpoints" / f"seed_{seed}"
        source = checkpoint_dir / "best.pt"
        config = RUN / f"config_seed_{seed}.json"
        snapshot = dict(base, seed=seed, checkpoint=str(source), source_checkpoint=str(source))
        if config.exists():
            snapshot = json.loads(config.read_text(encoding="utf-8"))
        else:
            config.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        prefix = f"seed_{seed}"
        run(f"{prefix}_train", config, (source, checkpoint_dir / "training.csv",
            HERE / "manifests" / f"source_seed_{seed}.json"), "--train")
        for setting in EVALUATIONS:
            result = HERE / "results" / f"{setting}_seed_{seed}.npz"
            if setting.startswith("s31_adapt_"):
                shot = setting.removeprefix("s31_adapt_")
                adapt = checkpoint_dir / f"s31_adapt_{shot}.pt"
                run(f"{prefix}_fit_{setting}", config, (adapt,), "--adapt-s31", "--adapt-shot", shot)
                args = ("--predict-s31-adapt", "--adapt-shot", shot, "--checkpoint", adapt)
            else:
                args = ("--predict-" + setting.replace("_", "-"), "--checkpoint", source)
            run(f"{prefix}_eval_{setting}", config, (result, result.with_suffix(".csv")), *args)

    with (RUN / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "setting", "mpjpe", "pa_mpjpe", "unit", "n_frames"])
        writer.writeheader()
        for seed in SEEDS:
            for setting in EVALUATIONS:
                path = HERE / "results" / f"{setting}_seed_{seed}.csv"
                with path.open(encoding="utf-8-sig", newline="") as rows:
                    overall, = [row for row in csv.DictReader(rows) if row["row_type"] == "overall"]
                count = 270 if setting == "e04_all" else 243
                if int(overall["n_frames"]) != count * 297 or not all(
                    math.isfinite(float(overall[k])) for k in ("mpjpe", "pa_mpjpe")
                ):
                    raise ValueError(f"Invalid overall result in {path}")
                writer.writerow(dict(seed=seed, setting=setting, **{k: overall[k] for k in
                    ("mpjpe", "pa_mpjpe", "unit", "n_frames")}))
    status("matrix", "completed")


if __name__ == "__main__":
    main()
