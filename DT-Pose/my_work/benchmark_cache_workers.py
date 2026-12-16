"""Compare 0/2/4 DataLoader workers using cached TF32 DT-Pose training."""
from argparse import Namespace
from contextlib import ExitStack
import json
import msvcrt
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def main():
    with ExitStack() as stack:
        # Do not compete for memory or GPU with either official run.
        for name in ("official_p3_run", "official_p3_tf32_run", "official_p3_fp16_pretrain_run"):
            path = HERE / name / "run.lock"
            if path.is_file():
                lock = stack.enter_context(path.open("r+b"))
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    raise SystemExit(f"Training is active ({name}); benchmark was not started.") from None
        compare()


def compare():
    import torch
    import run_official_p3 as runner

    def read(name):
        return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

    original = read("official_p3.json")
    common = read("config.json") | original | dict(device="cuda", source_cache=True)
    for key in ("dataset_root", "cache_root"):
        common[key] = str((HERE / common[key]).resolve())
    # Epoch 1 has the same masks, loss and warmup LR as the formal run.
    # Mark that short epoch complete so fit() can exercise the pose stage too.
    config = original | dict(cuda_matmul_precision="tf32", pretrain_epochs=1)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    with TemporaryDirectory(prefix=".smoke-cache-workers-", dir=HERE) as temp:
        for workers in (0, 2, 4):
            recipe = config | dict(workers=workers)
            args = Namespace(**(common | recipe | dict(official_config=recipe,
                                                        work=Path(temp) / f"workers_{workers}")))
            for phase, batches, interval in (("pretrain", 48, 8), ("train", 256, 32)):
                args.log_interval = interval
                result = runner.fit(args, phase, smoke_batches=batches, stop=1)
                seconds = result["elapsed"]
                print(f"BENCH workers={workers} phase={phase} batches={batches} seconds={seconds:.3f} "
                      f"batches_per_second={batches / seconds:.2f}", flush=True)
                del result
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
