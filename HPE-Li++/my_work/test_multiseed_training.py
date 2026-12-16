"""Quick CUDA/cache integration check: one training and validation batch per seed."""
import csv
import json
import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reproduce_hpe_li_pp as hpe


def main():
    config = hpe.HERE / "config.json"
    cache = hpe.HERE / json.loads(config.read_text(encoding="utf-8-sig"))["cache_root"]
    cmd = ["reproduce_hpe_li_pp.py", "--config", str(config), "--cache-root", str(cache),
           "--train", "--source-train-shot", "full", "--epochs", "1", "--max-batches", "1",
           "--seeds", "42", "43", "44"]
    with TemporaryDirectory(dir=hpe.HERE) as tmp, patch.object(hpe, "HERE", Path(tmp)), patch.object(sys, "argv", cmd):
        hpe.main()
        for seed in (42, 43, 44):
            name = f"full_seed_{seed}"
            manifest = json.loads((hpe.HERE / "manifests" / f"source_{name}.json").read_text(encoding="utf-8"))
            assert (manifest["seed"], manifest["source_train_shot"], len(manifest["train_frame_indices"])) == (seed, "full", 297)
            out = hpe.HERE / "checkpoints" / name
            with (out / "training.csv").open(encoding="utf-8-sig", newline="") as f:
                row, = csv.DictReader(f)
                assert row["epoch"] == "1"
            checkpoint = hpe.torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            assert (checkpoint["seed"], checkpoint["source_train_shot"]) == (seed, "full")
        for seeds, message in [(["42", "42"], "distinct"), (["41", "42"], "output already exists")]:
            with patch.object(sys, "argv", [*cmd[:-3], *seeds]), redirect_stderr(StringIO()) as err:
                try:
                    hpe.main()
                except SystemExit as exc:
                    assert exc.code == 2 and message in err.getvalue()
                else:
                    raise AssertionError("invalid multi-seed command was accepted")
        assert sorted(p.name for p in (hpe.HERE / "checkpoints").iterdir()) == [f"full_seed_{s}" for s in (42, 43, 44)]
    print("Serial multi-seed training and output protection passed.")


if __name__ == "__main__":
    main()
