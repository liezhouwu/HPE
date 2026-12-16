"""Compare cached DT-Pose TF32, FP16 AMP and BF16 AMP without writing checkpoints."""
from argparse import Namespace
from contextlib import ExitStack
from itertools import islice
import json
import msvcrt
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent


def compare():
    import torch
    from torch.utils.data import DataLoader
    import run_official_p3 as runner

    def read(name):
        return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

    args = Namespace(**(read("config.json") | read("official_p3.json")))
    assert args.workers == 0
    reference = runner.load_reference("dtpose_official_utils", "utils.py")
    torch.backends.cuda.matmul.fp32_precision = "tf32"  # Same fallback for all FP32 matmuls.
    torch.backends.cudnn.benchmark = False
    modes = (("tf32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16))
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        modes = modes[:-1]

    def measure(source, mode, dtype, pretrain, fixed_encoder):
        reference.setup_seed(args.seed)
        batch = args.pretrain_micro_batch if pretrain else args.batch_size
        group = args.pretrain_batch_size // batch if pretrain else 1
        count, warm = (48, 16) if pretrain else (256, 32)
        loader = DataLoader(source, batch_size=batch, shuffle=True, drop_last=True,
                            generator=torch.manual_seed(args.init_rand_seed), num_workers=0)
        if pretrain:
            model = runner.dt.pretrain_model(args).cuda().train()
            lr = args.pretrain_lr * args.pretrain_batch_size / 256 / (args.warmup_epochs + 1e-8)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                                          weight_decay=args.pretrain_weight_decay)
        else:
            with torch.random.fork_rng(devices=[]):
                encoder = runner.dt.pretrain_model(args).encoder
            encoder.load_state_dict(fixed_encoder)
            model = runner.dt.ViT_Pose_Decoder(encoder).cuda().train()
            optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                                        weight_decay=args.pose_weight_decay)
        # The official recipe sums rather than averages micro-batch gradients.
        scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=dtype == torch.float16)
        skipped = 0
        first_grad = None
        totals = [0.0, 0.0]
        optimizer.zero_grad()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()

        def forward_fp32_outputs(*inputs):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                outputs = model(*inputs)
            return tuple(x.float() for x in outputs)

        for i, (x, y) in enumerate(islice(loader, count), 1):
            x, y = x.cuda(), y.cuda()
            if pretrain:
                loss, mse = runner.pretrain_loss(forward_fp32_outputs, x, y, 0, args.mask_ratio, reference)
            else:
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    pred, _ = model(x)
                residual = pred.float() - y
                loss, mse = residual.norm(dim=-1).mean(), residual.detach().square().mean()
            scaler.scale(loss).backward()
            if i % group == 0:
                if i == group:
                    scaler.unscale_(optimizer)
                    first_grad = torch.cat([p.grad.detach().cpu().flatten() for p in model.parameters()
                                            if p.grad is not None])
                if scaler.is_enabled():
                    before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    skipped += scaler.get_scale() < before
                else:
                    optimizer.step()
                optimizer.zero_grad()
            totals[0] += float(loss.detach())
            totals[1] += float(mse.detach())
            if i == warm:
                torch.cuda.synchronize()
                steady = perf_counter()
        torch.cuda.synchronize()
        end = perf_counter()
        phase = "pretrain" if pretrain else "pose"
        step = next(iter(optimizer.state.values()))["step"].item() if pretrain and optimizer.state else None
        print(f"BENCH {phase} {mode} batches={count} total_s={end-start:.3f} "
              f"steady_ms={(end-steady)*1000/(count-warm):.3f} "
              f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.4f} "
              f"loss={totals[0]/count:.9f} mse={totals[1]/count:.9f} "
              f"finite_grad={bool(first_grad.isfinite().all())} skipped={skipped}/{count//group} "
              f"adam_steps={step}", flush=True)
        new_encoder = ({k: v.detach().cpu() for k, v in model.encoder.state_dict().items()}
                       if pretrain and mode == "tf32" else None)
        return first_grad, new_encoder

    fixed_encoder = None
    for pretrain in (True, False):
        source = runner.SourceFrames(args.dataset_root, pairs=pretrain, use_cache=True)
        baseline = None
        for mode, dtype in modes:
            grad, encoder = measure(source, mode, dtype, pretrain, fixed_encoder)
            if baseline is None:
                baseline = grad
            else:
                print(f"DIFF {'pretrain' if pretrain else 'pose'} {mode} vs tf32 "
                      f"first_grad_relative_l2={float((grad-baseline).norm()/baseline.norm()):.8f}", flush=True)
            if encoder is not None:
                fixed_encoder = encoder
            torch.cuda.empty_cache()


def main():
    with ExitStack() as stack:
        for name in ("official_p3_run", "official_p3_tf32_run", "official_p3_fp16_pretrain_run"):
            path = HERE / name / "run.lock"
            if path.is_file():
                lock = stack.enter_context(path.open("r+b"))
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    raise SystemExit(f"Training is active ({name}); benchmark was not started.") from None
        compare()


if __name__ == "__main__":
    main()
