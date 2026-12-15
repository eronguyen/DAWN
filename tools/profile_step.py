"""Where a training step's time goes, on one GPU: the data loader alone (samples/s with the
run's workers), then the step by part (DINO, RAFT flow target, VAE encode of the motion, the
expert's forward + backward), CUDA-synchronised.

    python tools/profile_step.py OUTPUT [group=option ...] [key=value ...]   (as train.py)
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra.utils import instantiate  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dawn.config import load_config  # noqa: E402


def main(argv):
    cfg = load_config(argv)
    device = torch.device("cuda")
    datasets = instantiate(cfg.data)
    batch_size, workers = int(cfg.train.batch_size), int(cfg.train.workers)
    loader = DataLoader(datasets.train, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=True, prefetch_factor=4 if workers else None,
                        persistent_workers=bool(workers))
    batches = iter(loader)
    for _ in range(workers or 2):                      # warm the workers up
        next(batches)
    start, count = time.perf_counter(), 3 * max(workers, 4)
    for _ in range(count):
        batch = next(batches)
    loading = count * batch_size / (time.perf_counter() - start)
    print(f"data loader: {loading:.0f} samples/s with {workers} workers (batch {batch_size})")

    model = instantiate(cfg.model, device=device)
    for message in model.initialize(cfg):
        print(message)
    if cfg.train.get("compile"):
        print("torch.compile:", ", ".join(model.compile_parts(cfg.train.get("compile_mode"))))
    parameters = model.trainable_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)
    timings = {}

    def timed(name, function):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - begin
            return result
        return wrapper

    model.observe = timed("dino", model.observe)
    model.target_image = timed("raft flow", model.target_image)
    model.motion_from_image = timed("vae encode", model.motion_from_image)
    steps, total = 6, 0.0
    warm = 4 if cfg.train.get("compile") else 2         # compilation happens in the first steps
    for step in range(steps + warm):
        sample = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                  for k, v in batch.items()}
        if step == warm:
            timings.clear()
            total = 0.0
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.training_loss(sample)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        total += time.perf_counter() - begin
        batch = next(batches)
    rest = total - sum(timings.values())
    print(f"step ({steps} steps, batch {batch_size}): {total / steps * 1000:.0f} ms = "
          f"{steps * batch_size / total:.0f} samples/s per GPU")
    for name, seconds in sorted({**timings, "expert fwd+bwd, rest": rest}.items(), key=lambda x: -x[1]):
        print(f"  {name:22s} {seconds / steps * 1000:7.1f} ms  {100 * seconds / total:5.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
