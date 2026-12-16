"""Compare source-validation and E04 masked CSI reconstruction at fixed MAE weights."""
from argparse import Namespace
import json

import numpy as np
import torch

import reproduce_dt_pose as dt
from summarize_pose_attribution import write_rows


def main():
    args = Namespace(**json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig")))
    args.work = dt.HERE
    args.smoke_limit = 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((dt.HERE / getattr(args, key)).resolve()))
    checkpoint = dt.require_checkpoint(dt.checkpoint_root(args) / "pretrain/last.pt", args, "pretrain")
    if checkpoint["epoch"] != checkpoint["recipe"]["pretrain_epochs"]:
        raise ValueError("The reconstruction probe requires completed pretraining")
    args.mask_ratio = checkpoint["recipe"]["mask_ratio"]
    torch.set_num_threads(2)
    model = dt.pretrain_model(args).eval()
    model.load_state_dict(checkpoint["state_dict"])

    source = dt.source_manifest(args)
    rooms = [(scene, source["validation_subjects"]) for scene in dt.SOURCE_SCENES]
    rooms.append((dt.TARGET_SCENES[0], dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS))
    rows = []
    with torch.inference_mode():
        for scene, subjects in rooms:
            # Pair by action and temporal position. Reset so each subject receives the same masks.
            room_subjects = [s for s in subjects if (int(s[1:]) - 1) // 10 + 1 == int(scene[1:])]
            losses = []
            for subject in room_subjects:
                np.random.seed(args.seed)
                frames = dt.DTPoseFrames(args, (scene,), (subject,), shot="4shot", mode="predict")
                loader = torch.utils.data.DataLoader(frames, batch_size=16, shuffle=False)
                for batch in loader:
                    csi = batch["csi"]
                    prediction, mask = model.decoder(*model.encoder(csi))
                    masked = mask.bool()
                    visible = ~masked
                    antenna_mean = (csi * visible).sum((2, 3), keepdim=True) / visible.sum((2, 3), keepdim=True)
                    elements = masked.sum((1, 2, 3))
                    mae = ((prediction - csi).square() * masked).sum((1, 2, 3)) / elements
                    antenna = ((antenna_mean - csi).square() * masked).sum((1, 2, 3)) / elements
                    losses.append(torch.stack((mae, antenna), dim=1).numpy())
            by_frame = np.concatenate(losses)
            if len(by_frame) != len(room_subjects) * 27 * 4 or not np.isfinite(by_frame).all():
                raise ValueError(f"Incomplete or invalid reconstruction scores in {scene}")
            mae_mse, antenna_mean_mse = by_frame.mean(axis=0, dtype=np.float64)
            rows.append((scene, checkpoint["epoch"], len(room_subjects), len(by_frame), mae_mse, antenna_mean_mse,
                         mae_mse / antenna_mean_mse))
            print(rows[-1], flush=True)
    write_rows(dt.HERE / "attribution/mae_room_reconstruction.csv",
               ("scene", "pretrain_epoch", "subjects", "n_frames", "masked_mae_mse", "masked_antenna_mean_mse",
                "mae_over_antenna_mean_mse"), rows)


if __name__ == "__main__":
    main()
