"""Audit raw MM-Fi CSI phase stability on E01-E03 without training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOMS = ("E01", "E02", "E03")
PAIRS = ((0, 1), (1, 2), (0, 2))
PI = float(np.pi)


def circular_std(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Circular standard deviation in radians."""
    resultant = np.abs(np.mean(np.exp(1j * x), axis=axis))
    return np.sqrt(np.maximum(0.0, -2.0 * np.log(np.clip(resultant, 1e-12, 1.0))))


def wrap_phase(x: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * x))


def summarize(values: list[float]) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "count": int(x.size),
        "mean_rad": float(x.mean()),
        "median_rad": float(np.median(x)),
        "p90_rad": float(np.quantile(x, 0.90)),
        "p95_rad": float(np.quantile(x, 0.95)),
        "max_rad": float(x.max()),
    }


def select_files(room_dir: Path, max_files: int | None) -> list[Path]:
    files = sorted(room_dir.glob("S*/A*/wifi-csi/frame*.mat"))
    if max_files is None or len(files) <= max_files:
        return files
    indices = np.linspace(0, len(files) - 1, max_files, dtype=np.int64)
    return [files[int(i)] for i in indices]


def audit_room(room_dir: Path, max_files: int | None) -> dict:
    all_files = sorted(room_dir.glob("S*/A*/wifi-csi/frame*.mat"))
    files = select_files(room_dir, max_files)
    phase_std = [[] for _ in range(3)]
    delta_std = [[] for _ in PAIRS]
    phase_values: list[float] = []
    amp_values: list[float] = []
    nonfinite_phase = nonfinite_amp = 0
    bad_shapes = 0
    outside_pi = 0
    total_phase_values = 0
    selected_names: list[str] = []

    for path in files:
        mat = loadmat(path, variable_names=("CSIamp", "CSIphase"))
        amp = np.asarray(mat["CSIamp"], dtype=np.float64)
        phase = np.asarray(mat["CSIphase"], dtype=np.float64)
        selected_names.append(str(path))
        if amp.shape != (3, 114, 10) or phase.shape != (3, 114, 10):
            bad_shapes += 1
            continue

        amp_values.extend(amp[np.isfinite(amp)].ravel().tolist())
        phase_values.extend(phase[np.isfinite(phase)].ravel().tolist())
        nonfinite_amp += int((~np.isfinite(amp)).sum())
        nonfinite_phase += int((~np.isfinite(phase)).sum())
        outside_pi += int((np.abs(phase[np.isfinite(phase)]) > PI + 1e-5).sum())
        total_phase_values += phase.size

        for antenna in range(3):
            phase_std[antenna].extend(circular_std(phase[antenna], axis=-1).ravel().tolist())
        for slot, (a, b) in enumerate(PAIRS):
            delta = wrap_phase(phase[a] - phase[b])
            delta_std[slot].extend(circular_std(delta, axis=-1).ravel().tolist())

    return {
        "room": room_dir.name,
        "files_available": len(all_files),
        "files_audited": len(files),
        "bad_shapes": bad_shapes,
        "amp": {
            "finite_values": len(amp_values),
            "nonfinite_values": nonfinite_amp,
            "min": float(np.min(amp_values)) if amp_values else None,
            "max": float(np.max(amp_values)) if amp_values else None,
        },
        "phase": {
            "finite_values": len(phase_values),
            "nonfinite_values": nonfinite_phase,
            "min": float(np.min(phase_values)) if phase_values else None,
            "max": float(np.max(phase_values)) if phase_values else None,
            "outside_minus_pi_plus_pi": outside_pi,
            "total_values": total_phase_values,
        },
        "raw_phase_circular_std_by_antenna": {
            f"antenna_{i + 1}": summarize(values) for i, values in enumerate(phase_std)
        },
        "delta_phase_circular_std_by_pair": {
            f"antenna_{a + 1}{b + 1}": summarize(delta_std[i])
            for i, (a, b) in enumerate(PAIRS)
        },
        "selected_files": selected_names,
    }


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# Raw CSIphase physical audit (E01-E03)",
        "",
        "The audit uses only raw wifi-csi/frame*.mat files from E01-E03. Each statistic is computed within the original ten-packet frame; no recording-level mean, temporal context, E04 data, or model training is used.",
        "",
        "## Summary",
        "",
        "| Room | Audited files | Phase range | Nonfinite phase | Outside [-pi,pi] |",
        "|---|---:|---:|---:|---:|",
    ]
    for room in result["rooms"]:
        phase = room["phase"]
        lines.append(
            f"| {room['room']} | {room['files_audited']} | "
            f"[{phase['min']:.6f}, {phase['max']:.6f}] | "
            f"{phase['nonfinite_values']} | {phase['outside_minus_pi_plus_pi']} |"
        )
    lines += [
        "",
        "Circular standard deviation is in radians and is computed over the ten packets for each link/subcarrier.",
        "",
        "| Room | Raw phase median / p90 (rad) | dphi12 median / p90 | dphi23 median / p90 | dphi13 median / p90 |",
        "|---|---:|---:|---:|---:|",
    ]
    for room in result["rooms"]:
        raw = room["raw_phase_circular_std_by_antenna"]
        delta = room["delta_phase_circular_std_by_pair"]
        raw_all = [raw[f"antenna_{i}"] for i in ("1", "2", "3")]
        raw_med = float(np.mean([x["median_rad"] for x in raw_all]))
        raw_p90 = float(np.mean([x["p90_rad"] for x in raw_all]))
        cells = []
        for pair in ("12", "23", "13"):
            x = delta[f"antenna_{pair}"]
            cells.append(f"{x['median_rad']:.4f} / {x['p90_rad']:.4f}")
        lines.append(f"| {room['room']} | {raw_med:.4f} / {raw_p90:.4f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Interpretation gate: a useful shared-clock phase representation should show materially lower packet dispersion after taking inter-antenna phase differences. This audit alone does not establish cross-room pose transfer; it only decides whether the phase input is physically stable enough for the next controlled comparison.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path(r"D:\OUC\summer_vocation\dataset\my_dataset"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("phase_audit_E01_E03.json"))
    parser.add_argument("--max-files-per-room", type=int, default=None)
    args = parser.parse_args()

    rooms = []
    for room in ROOMS:
        room_dir = args.dataset_root / room
        if not room_dir.is_dir():
            raise FileNotFoundError(room_dir)
        rooms.append(audit_room(room_dir, args.max_files_per_room))
    result = {
        "protocol": {
            "rooms": list(ROOMS),
            "packets_per_frame": 10,
            "uses_recording_mean": False,
            "reads_e04": False,
            "trains_model": False,
        },
        "rooms": rooms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(result, args.out.with_suffix(".md"))
    for room in rooms:
        print(json.dumps({
            "room": room["room"],
            "files_audited": room["files_audited"],
            "phase_range": [room["phase"]["min"], room["phase"]["max"]],
            "phase_nonfinite": room["phase"]["nonfinite_values"],
            "phase_outside_pi": room["phase"]["outside_minus_pi_plus_pi"],
            "raw_phase_median_rad": float(np.mean([
                room["raw_phase_circular_std_by_antenna"][f"antenna_{i}"]["median_rad"]
                for i in (1, 2, 3)
            ])),
            "delta_medians_rad": {
                pair: room["delta_phase_circular_std_by_pair"][f"antenna_{pair}"]["median_rad"]
                for pair in ("12", "23", "13")
            },
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
