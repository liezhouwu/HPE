"""Check full-epoch sampler RNG for the historical and official P3 loops (CPU only)."""
import hashlib

import torch
from torch.utils.data import DataLoader

from run_official_p3 import training_batches


def trace(n, batch_size, truncate):
    generator = torch.Generator().manual_seed(0)
    loader = DataLoader(range(n), batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=generator, num_workers=0)
    for epoch in range(1, 4):
        batches = training_batches(loader, exhaust=not truncate)
        ids = torch.cat(list(batches))
        yield epoch, ids, generator.get_state()
        # One validation DataLoader base-seed draw per pose epoch; none for the first 3 MAE epochs.
        if batch_size == 32:
            torch.empty((), dtype=torch.int64).random_(generator=generator)


def main():
    torch.set_num_threads(1)
    n = 810 * 296
    print(f"torch={torch.__version__} source_anchors={n}")
    for batch_size in (256, 32):
        for (epoch, official, official_state), (_, old, old_state) in zip(
                trace(n, batch_size, False), trace(n, batch_size, True), strict=True):
            equal = int((official == old).sum())
            fingerprint = [hashlib.sha256(x.numpy().tobytes()).hexdigest()[:14] for x in (official, old)]
            print(f"batch={batch_size} epoch={epoch} equal_positions={equal}/{len(official)} "
                  f"rng_equal={torch.equal(official_state, old_state)} sha256={fingerprint}")
            assert len(official) == len(old) == (n // batch_size) * batch_size
            assert official.equal(old) == (epoch == 1) and not official_state.equal(old_state)
            if epoch == 1:
                restored = torch.Generator().set_state(old_state)
                torch.randperm(n, generator=restored)
                assert restored.get_state().equal(official_state)


if __name__ == "__main__":
    main()
