"""Build or resume the shared official-format CSI cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from csi_cache import build_cache

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    dataset_root = Path(config["dataset_root"])
    cache_root = Path(config["cache_root"])
    if not cache_root.is_absolute():
        cache_root = (args.config.resolve().parent / cache_root).resolve()
    build_cache(dataset_root, cache_root, config.get("cache_dtype", "float32"),
                tuple(config.get("scenes", ("E01", "E02", "E03", "E04"))))


if __name__ == "__main__":
    main()
