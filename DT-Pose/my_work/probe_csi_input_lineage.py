"""Audit the local MM-Fi MAT -> NPY -> DT-Pose cache chain, without writing to the dataset."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from csi_cache.cache import EXPECTED_CACHE_SHAPE, FRAMES_PER_SEQUENCE, cache_path


def check_training_cache(official, dataset):
    """Compare the actual official-profile source cache with the official MAT feeder."""
    cache = HERE / "source_mat_cache_v1"
    stamp = json.loads((cache / "dataset.json").read_text(encoding="utf-8"))
    assert Path(stamp["dataset_root"]).resolve() == dataset.resolve()
    # Five predeclared adjacent-frame pairs across the complete recording.
    anchors = (1, 73, 149, 222, 296)
    rows = []
    shapes = EXPECTED_CACHE_SHAPE
    for subject in range(1, 31):
        scene, subject_id = f"E{(subject - 1) // 10 + 1:02d}", f"S{subject:02d}"
        for action in range(1, 28):
            key = scene, subject_id, f"A{action:02d}"
            cached = np.load(cache_path(cache, *key), mmap_mode="r", allow_pickle=False)
            if cached.shape != shapes or cached.dtype != np.float32:
                raise ValueError(f"Invalid source cache shape or dtype for {key}")
            for anchor in anchors:
                for frame in (anchor, anchor + 1):
                    mat = dataset.joinpath(*key, "wifi-csi", f"frame{frame:03d}.mat")
                    raw = official.MMFi_Dataset.read_frame(None, str(mat)).astype(np.float32)
                    x = cached[frame - 1, 0]
                    if raw.shape != x.shape or not np.isfinite(raw).all() or not np.isfinite(x).all():
                        raise ValueError(f"Invalid source cache frame for {key}, {frame}")
                    rows.append((*key, anchor, frame, bool(np.array_equal(raw, x)),
                                 float(np.max(np.abs(raw - x)))))
            del cached
    output = HERE / "attribution/official_p3_training_cache_lineage.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scene", "subject", "action", "pair_anchor_frame", "frame", "exact_f32", "max_abs_delta"))
        writer.writerows(rows)
    for scene in ("E01", "E02", "E03"):
        group = [r for r in rows if r[0] == scene]
        print(f"TRAIN_CACHE {scene}: exact={sum(r[-2] for r in group)}/{len(group)} "
              f"max_abs={max(r[-1] for r in group):.9g}", flush=True)
    assert len(rows) == 8100 and max(row[-1] for row in rows) <= 1e-6, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", action="store_true", help="audit source MAT cache instead of shared cache")
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    dataset = HERE / config["dataset_root"]
    cache = HERE / config["cache_root"]
    path = HERE.parent / "official_code/feeder/mmfi.py"
    spec = importlib.util.spec_from_file_location("official_mmfi", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    if args.train_cache:
        config = json.loads((HERE / "official_p3.json").read_text(encoding="utf-8-sig"))
        check_training_cache(official, Path(config["dataset_root"]))
        return
    expected_names = {f"frame{i:03d}" for i in range(1, FRAMES_PER_SEQUENCE + 1)}
    rows = []
    for subject in range(1, 41):
        scene, subject_id = f"E{(subject - 1) // 10 + 1:02d}", f"S{subject:02d}"
        for action in range(1, 28):
            key = scene, subject_id, f"A{action:02d}"
            directory = dataset.joinpath(*key)
            csi = directory / "wifi-csi"
            for suffix in ("mat", "npy"):
                actual_names = {p.stem for p in csi.glob(f"frame*.{suffix}")}
                if actual_names != expected_names:
                    raise ValueError(f"Invalid {suffix} frame list in {csi}")
            gt = np.load(directory / "ground_truth.npy", allow_pickle=False)
            if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3) or not np.isfinite(gt).all():
                raise ValueError(f"Invalid ground truth in {directory}")
            cached = np.load(cache_path(cache, *key), mmap_mode="r", allow_pickle=False)
            if cached.shape != EXPECTED_CACHE_SHAPE or cached.dtype != np.float32:
                raise ValueError(f"Invalid cache for {key}")
            for frame in (1, 149, 297):
                mat = csi / f"frame{frame:03d}.mat"
                raw = loadmat(mat, variable_names=["CSIamp"])["CSIamp"]
                npy = np.load(mat.with_suffix(".npy"), allow_pickle=False)
                exact = npy.dtype == np.float32 and np.array_equal(raw.astype(np.float32), npy, equal_nan=True)
                normalized = official.MMFi_Dataset.read_frame(None, str(mat))
                difference = float(np.max(np.abs(normalized - cached[frame - 1, 0])))
                rows.append((*key, frame, exact, difference))
    output = HERE / "attribution/csi_input_lineage.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scene", "subject", "action", "frame", "mat_float32_equals_npy", "official_cache_max_abs"))
        writer.writerows(rows)
    for scene in ("E01", "E02", "E03", "E04"):
        group = [row for row in rows if row[0] == scene]
        print(f"{scene}: frames={len(group)} exact_raw={sum(row[-2] for row in group)} "
              f"official_cache_max_abs={max(row[-1] for row in group):.9g}", flush=True)
    print(f"recordings={len(rows) // 3} CSV={output}", flush=True)
    if not all(row[-2] and row[-1] <= 1e-6 for row in rows):
        raise ValueError("MAT/NPY/cache mismatch; see the per-frame CSV")


if __name__ == "__main__":
    main()
