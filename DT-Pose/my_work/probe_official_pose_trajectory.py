"""Diagnostic replay from the frozen 100-epoch encoder; E04 never selects weights."""
from argparse import ArgumentParser, Namespace
import csv
from itertools import islice
import json
from math import isfinite
import msvcrt
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_official_p3 as runner
from run_official_p3 import dt

RUN = runner.HERE / "official_p3_fp16_pretrain_run"
OUT = runner.HERE / "attribution/official_p3_fp16_trajectory"
EPOCHS = (1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)


def head(model, features):
    x = (features.unsqueeze(2).expand(-1, -1, model.keypoints) + model.pose_prompt.unsqueeze(0)).permute(0, 2, 1)
    x = model.gconv1(x, model.adj_matrix)
    x = model.gconv2(x, model.adj_matrix)
    x = model.gconv3(x, model.adj_matrix)
    x = model.transformer_encoder1(x)
    x = model.transformer_encoder2(x)
    return model.fc(model.transformer_encoder3(x))


def read(name):
    return json.loads((runner.HERE / name).read_text(encoding="utf-8-sig"))


def load_args():
    args = Namespace(**(read("config.json") | read("official_p3.json")))
    args.cache_root = str((runner.HERE / args.cache_root).resolve())
    args.smoke_limit = 0
    return args


def train(args, smoke, exhaust_loader, *, out=None, prior=None, on_snapshot=None):
    if out is None:
        out = OUT.with_name(OUT.name + "_exhaust") if exhaust_loader else OUT
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.benchmark = False
    reference = runner.load_reference("ref", runner.OFFICIAL / "utils.py")
    if prior is None:
        prior = dt.load_checkpoint(RUN / "checkpoints/seed_42/full/pretrain/last.pt")
        assert prior["epoch"] == 100 and prior["recipe"]["pretrain_autocast_dtype"] == "float16"
    data = runner.SourceFrames(args.dataset_root, False, use_cache=True)
    reference.setup_seed(args.seed)
    generator = torch.manual_seed(args.init_rand_seed)
    with torch.random.fork_rng(devices=[]):
        encoder = dt.pretrain_model(args).encoder
    encoder.load_state_dict({k.removeprefix("encoder."): v for k,v in prior["state_dict"].items() if k.startswith("encoder.")})
    model = dt.ViT_Pose_Decoder(encoder).cuda().train()
    del prior
    opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                          weight_decay=args.pose_weight_decay)
    trainables = tuple(p for p in model.parameters() if p.requires_grad)
    head_names = {name for name, p in model.named_parameters() if p.requires_grad}
    rng = dt.rng_state()
    n = 256 if smoke else len(data)
    feature = torch.empty((n, model.emb_dim), device="cuda")
    target = torch.empty((n, 17, 3), device="cuda")
    counter = 0
    began = perf_counter()
    with torch.no_grad():
        for x, y in islice(DataLoader(data, batch_size=args.batch_size, num_workers=0), n // args.batch_size + bool(n % args.batch_size)):
            _, f = model(x.cuda())
            feature[counter:counter+len(f)].copy_(f)
            target[counter:counter+len(f)].copy_(y)
            counter += len(f)
    assert counter == n
    torch.cuda.synchronize()
    print(f"source: cached {counter} pooled frozen features in {perf_counter()-began:.1f}s", flush=True)
    dt.restore_rng(rng)

    loader = DataLoader(range(n), batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator)
    # Compare the exact training batch on both paths; preserve sampler and CUDA RNG for replay.
    first = next(iter(loader))
    x = torch.from_numpy(np.stack([data[int(j)][0] for j in first])).cuda()
    y = target[first.cuda()]
    rng_pair = dt.rng_state()
    direct, direct_feature = model(x)
    direct_grad = torch.autograd.grad((direct-y).norm(dim=-1).mean(), trainables)
    dt.restore_rng(rng_pair)
    cached = head(model, feature[first.cuda()])
    cache_grad = torch.autograd.grad((cached-y).norm(dim=-1).mean(), trainables)
    feature_delta = (direct_feature - feature[first.cuda()]).abs().max().item()
    pred_delta = (direct-cached).abs().max().item()
    grad_l2 = (sum((a-b).square().sum() for a,b in zip(direct_grad, cache_grad)) /
               sum(a.square().sum() for a in direct_grad)).sqrt().item()
    print(f"cache guard: feature max={feature_delta:.6g}, pose max={pred_delta:.6g}m, relative gradient L2={grad_l2:.6g}", flush=True)
    assert feature_delta <= 3e-5 and pred_delta <= 2e-6 and grad_l2 <= 5e-4
    dt.restore_rng(rng)
    if smoke:
        return
    out.mkdir(parents=True, exist_ok=True)
    final = out / "epoch_050.pt"
    start_epoch = 1
    if on_snapshot is not None:
        snapshots = sorted(out.glob("epoch_*.pt"))
        if snapshots:
            saved = dt.load_checkpoint(snapshots[-1])
            model.load_state_dict(saved["head"], strict=False)
            opt.load_state_dict(saved["optimizer"])
            dt.restore_rng(saved["rng"])
            on_snapshot(model, saved["epoch"], saved["train_mse"])
            start_epoch = saved["epoch"] + 1
    elif final.exists():
        raise FileExistsError(f"Replay already finished: {final}")
    for epoch in range(start_epoch, args.epochs+1):
        began = perf_counter()
        mse = torch.zeros((), dtype=torch.float64, device="cuda")
        # Drop the same tail in both arms. Only full iteration advances sampler RNG to exhaustion.
        epoch_batches = runner.training_batches(loader, exhaust=exhaust_loader)
        batches = torch.stack(list(epoch_batches)).cuda()
        for ids in batches:
            pred = head(model, feature[ids])
            residual = pred - target[ids]
            loss = residual.norm(dim=-1).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
            mse += residual.detach().square().mean()
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        value = mse.item() / len(batches)
        print(f"epoch={epoch}/{args.epochs} batches={len(batches)} train_mse={value:.9f} elapsed_s={perf_counter()-began:.1f}", flush=True)
        if epoch in EPOCHS or (exhaust_loader and on_snapshot is None):
            snapshot = {
                "epoch": epoch, "train_mse": value,
                "head": {k: v.cpu() for k,v in model.state_dict().items() if k in head_names},
            }
            if on_snapshot is not None:
                snapshot.update(optimizer=opt.state_dict(), rng=dt.rng_state())
            dt.atomic_save(out / f"epoch_{epoch:03}.pt", snapshot, checkpoint=True)
            if on_snapshot is not None:
                on_snapshot(model, epoch, value)


def subject_scores(pred, truth, subjects, evaluate):
    rows = []
    subjects = np.asarray(subjects)
    for subject in dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS:
        mask = subjects == subject
        if mask.sum() != 27:
            raise ValueError(f"E04 trajectory requires 27 sequences per subject: {subject}")
        p, y = pred[mask].reshape(-1, 17, 3), truth[mask].reshape(-1, 17, 3)
        mpjpe, pa = evaluate(p, y)
        root = (p[:, 0] - y[:, 0]) * 1000
        rows.append((subject, len(p), mpjpe, pa, float(np.linalg.norm(root, axis=-1).mean()),
                     float(root[:, 0].mean())))
    return rows


def write_score_table(path, fields, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    temp.replace(path)


SCORE_FIELDS = ("epoch", "source_train_mse", "mpjpe_mm", "pa_mpjpe_mm", "root_error_mm", "root_x_bias_mm")


def load_live_scores(arm):
    path = arm / "e04_selection_live.csv"
    if not path.is_file():
        return {}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SCORE_FIELDS:
            raise ValueError(f"Invalid E04 score columns: {path}")
        for row in reader:
            epoch = int(row["epoch"])
            values = tuple(float(row[field]) for field in SCORE_FIELDS[1:])
            if (epoch not in EPOCHS or epoch in rows or not all(map(isfinite, values))
                    or not (arm / f"epoch_{epoch:03}.pt").is_file()):
                raise ValueError(f"Invalid previously scored E04 epoch {epoch}: {path}")
            rows[epoch] = (epoch, *values)
    return rows


def e04_features(args):
    from summarize_pose_attribution import load_predictions

    torch.backends.cuda.matmul.fp32_precision = "ieee"
    model = dt.pose_model().cuda().eval()
    best = dt.load_checkpoint(RUN / "checkpoints/seed_42/full/best.pt")
    assert best["epoch"] == 50
    model.load_state_dict(best["state_dict"])
    data = dt.DTPoseFrames(args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS, mode="predict")
    expected = [seq[:3] for seq in data.sequences]
    archived = load_predictions(RUN / "results/full/e04_all_seed_42.npz", expected)
    loader = dt.make_loader(args, data)
    features = []
    offset = 0
    max_delta = 0.0
    with torch.inference_mode():
        for batch in loader:
            pred, f = model(batch["csi"].cuda())
            ref = archived.reshape(-1, 17, 3)[offset:offset+len(pred)]
            max_delta = max(max_delta, float(np.abs(pred.cpu().numpy() - ref).max()))
            features.append(f)
            offset += len(pred)
        assert offset == len(data) == 80190 and max_delta < 0.001
        truth = np.stack([np.load(s[3] / "ground_truth.npy", allow_pickle=False) for s in data.sequences])
    return model, features, data, expected, archived, truth


def group_e04_head_batches(model, features, archived):
    """Cut repeated head launch overhead without changing encoder inputs or the shared scorer."""
    grouped = torch.cat(features).split(512)
    start = perf_counter()
    check = torch.cat([head(model, f) for f in grouped]).cpu().numpy().reshape(archived.shape)
    max_delta_mm = 1000 * float(np.max(np.abs(check - archived)))
    if not isfinite(max_delta_mm) or max_delta_mm > 0.005:
        print(f"E04_HEAD_BATCH fallback archive_delta={max_delta_mm:.6f} mm", flush=True)
        return features
    print(f"E04_HEAD_BATCH grouped=512 archive_delta={max_delta_mm:.6f} mm "
          f"guard_seconds={perf_counter()-start:.2f}", flush=True)
    return grouped


def score(args, exhaust_loader, *, watch=False, watch_hours=3):
    out = OUT.with_name(OUT.name + "_exhaust") if exhaust_loader else OUT
    import sys
    from summarize_pose_attribution import archived_overall
    sys.path.insert(0, str(runner.HERE.parents[1]))
    from evaluate.mmfi_evaluation import evaluate_predictions_mm

    arms = (OUT, OUT.with_name(OUT.name + "_exhaust")) if watch else (out,)
    rows = {arm: load_live_scores(arm) if watch else {} for arm in arms}
    torch.set_num_threads(1)
    if watch:
        print("E04_WATCH_RESUME " + " ".join(f"{arm.name}={len(scored)}/{len(EPOCHS)}"
                                            for arm, scored in rows.items()), flush=True)
    model, features, data, expected, archived, truth = e04_features(args)
    with torch.inference_mode():
        if exhaust_loader and not watch:
            features = group_e04_head_batches(model, features, archived)
        fields = SCORE_FIELDS
        per_subject = {}
        subjects = [key[1] for key in expected]
        deadline = perf_counter() + watch_hours * 3600
        while True:
            for arm in arms:
                scored = rows[arm]
                updated = False
                epochs = range(1, args.epochs + 1) if exhaust_loader and not watch else EPOCHS
                for epoch in epochs:
                    path = arm / f"epoch_{epoch:03}.pt"
                    if epoch in scored or not path.is_file():
                        continue
                    snapshot = dt.load_checkpoint(path)
                    assert snapshot["epoch"] == epoch
                    model.load_state_dict(snapshot["head"], strict=False)
                    pred = torch.cat([head(model, f) for f in features]).cpu().numpy().reshape(truth.shape)
                    if watch:
                        mp, pa = evaluate_predictions_mm(pred.reshape(-1, 17, 3), truth.reshape(-1, 17, 3))
                    else:
                        per_subject[epoch] = detail = subject_scores(pred, truth, subjects, evaluate_predictions_mm)
                        mp, pa = np.average([r[2:4] for r in detail], axis=0, weights=[r[1] for r in detail]).tolist()
                    root = (pred - truth)[:, :, 0] * 1000
                    row = (epoch, snapshot["train_mse"], mp, pa,
                           float(np.linalg.norm(root, axis=-1).mean()), float(root[:, :, 0].mean()))
                    scored[epoch] = row
                    updated = True
                    print(f"E04_DIAGNOSTIC arm={arm.name} epoch={epoch} MPJPE={mp:.3f} PA={pa:.3f} "
                          f"root={row[4]:.3f} Xbias={row[5]:.3f}", flush=True)
                    if epoch == 50 and arm == OUT:
                        original = archived_overall(RUN / "results/full/e04_all_seed_42.npz")
                        mp_delta, pa_delta = mp - float(original["mpjpe"]), pa - float(original["pa_mpjpe"])
                        paired_mm = np.linalg.norm(pred - archived, axis=-1).mean() * 1000
                        print(f"REPLAY_ENDPOINT vs archived: MPJPE={mp_delta:+.4f} mm PA={pa_delta:+.4f} mm "
                              f"paired mean joint distance={paired_mm:.4f} mm", flush=True)
                if not updated:
                    continue
                output = arm / ("e04_selection_live.csv" if watch else "e04_diagnostic.csv")
                write_score_table(output, fields, (scored[k] for k in sorted(scored)))
                if not watch:
                    write_score_table(arm / "e04_diagnostic_by_subject.csv", ("epoch", "subject", "n_frames", *fields[2:]),
                                      ((k, *result) for k in sorted(per_subject) for result in per_subject[k]))
                if watch or exhaust_loader:
                    best_row = min(scored.values(), key=lambda row: (row[2], row[0]))
                    final_row = scored.get(50)
                    summary = dict(
                        diagnostic_only=True, selection_metric="mpjpe_mm", frames=len(data),
                        planned_epochs=list(epochs), scored_epochs=sorted(scored),
                        best_e04_so_far=dict(zip(fields, best_row)),
                        fixed_final_epoch=dict(zip(fields, final_row)) if final_row is not None else None,
                        improvement_vs_fixed_final_mm=final_row[2] - best_row[2] if final_row is not None else None,
                        complete=len(scored) == len(epochs),
                    )
                    name = "e04_selection_live.json" if watch else "e04_selection_all_epochs.json"
                    dt.atomic_save(arm / name, summary)
                    print(f"E04_SELECTION arm={arm.name} scored={len(scored)}/{len(epochs)} "
                          f"best_epoch_so_far={best_row[0]} MPJPE={best_row[2]:.3f} "
                          f"gain_vs_fixed_final_mm={summary['improvement_vs_fixed_final_mm']}", flush=True)
            if not watch or all(len(scored) == len(EPOCHS) for scored in rows.values()):
                return
            if perf_counter() >= deadline:
                raise TimeoutError(f"E04 live watch stopped after {watch_hours} hours; partial scores are retained")
            sleep(10)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "score", "watch-e04"))
    parser.add_argument("--exhaust-loader", action="store_true",
                        help="match official epoch iterator exhaustion; write isolated _exhaust output")
    parser.add_argument("--watch-hours", type=float, default=3, help="maximum live scoring wait (hours)")
    action = parser.parse_args()
    if action.action == "watch-e04":
        if action.exhaust_loader:
            parser.error("watch-e04 already watches both arms")
        if not isfinite(action.watch_hours) or action.watch_hours <= 0:
            parser.error("--watch-hours must be finite and positive")
        # Only read atomically published diagnostic snapshots; never acquire/modify the train lock.
        with (OUT / "e04_selection_live.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            score(load_args(), False, watch=True, watch_hours=action.watch_hours)
        return
    with (RUN / "run.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        args = load_args()
        if action.action == "score":
            score(args, action.exhaust_loader)
            if action.exhaust_loader:
                from summarize_official_p3_selection import main as summarize_selection
                summarize_selection()
        else:
            train(args, action.action == "smoke", action.exhaust_loader)


if __name__ == "__main__":
    main()
