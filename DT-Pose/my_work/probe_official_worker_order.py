"""Test whether Windows loader workers change the DT-Pose P3 sampler order and main RNG."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
import struct

import torch
from torch.utils.data import DataLoader


def trace(n, batch, workers, *, full=True):
    generator = torch.Generator().manual_seed(0)
    # Transport plain IDs, not data or GPU tensors; no per-sample random operations in the real feeder either.
    train = DataLoader(range(n), batch_size=batch, shuffle=True, drop_last=True,
                       generator=generator, num_workers=workers, collate_fn=tuple)
    for epoch in (1, 2):
        ordered = sha256()
        epoch_batches = train if full else islice(train, len(train))
        seen = 0
        for ids in epoch_batches:
            ordered.update(struct.pack(f"<{batch}I", *ids))
            seen += len(ids)
        assert seen == n // batch * batch
        end_training = generator.get_state()
        if batch == 32:
            # Validation is sequential/ordered, sharing the CPU generator and using one base seed.
            torch.empty((), dtype=torch.int64).random_(generator=generator)
        yield ordered.hexdigest(), end_training, generator.get_state()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, choices=(2, 4, 8))
    cli = parser.parse_args()
    torch.set_num_threads(1)
    n = 810 * 296
    for phase, batch in (("pretrain", 256), ("pose", 32)):
        control = list(trace(n, batch, 0))
        actual = list(trace(n, batch, cli.workers))
        assert control[0][0] != control[1][0]
        for epoch, ((digest, end, val), (other, other_end, other_val)) in enumerate(zip(control, actual, strict=True), 1):
            assert digest == other and torch.equal(end, other_end) and torch.equal(val, other_val)
            print(f"WORKER_ORDER stage={phase} workers=0/{cli.workers} epoch={epoch} "
                  f"anchors={n//batch*batch} sha256={digest} rng=equal", flush=True)
        # Terminates after exactly the same number of yielded batches as the historical loop.
        first = next(trace(n, batch, cli.workers, full=False))
        print(f"WORKER_PREFETCH stage={phase} workers={cli.workers} "
              f"legacy_epoch1_order_equal={first[0] == control[0][0]} "
              f"legacy_epoch1_rng_equal={torch.equal(first[1], control[0][1])}", flush=True)


if __name__ == "__main__":
    main()
