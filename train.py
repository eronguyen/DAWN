"""Train a model on a dataset, both named by the run config.

    python -m torch.distributed.run --standalone --nproc-per-node=4 \\
        train.py OUTPUT [group=option ...] [key=value ...]

The config is composed by Hydra from the groups of configs (config.yaml lists them):
`stage=expert model/expert=smile train.batch_size=64` picks options of
groups and overrides single keys. `model` and `data` carry a `_target_` each and are
instantiated here, so a new architecture is a class in dawn/models/arch plus a file in
configs/model; what the trainer asks of a model is listed in dawn/trainer.py.

Re-running the same command resumes from OUTPUT/checkpoints. `probe=N` runs N updates
without checkpoints and prints peak GPU memory. Each checkpoint also writes
OUTPUT/exports/step_N/, what the model exports for inference (DAWN: the policy that
`evaluation.calvin` runs).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sys
import uuid
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dawn.config import load_config
from dawn.log import setup_logging, show_config
from dawn.trainer import Trainer, build_accelerator, holds_model, latest_checkpoint

log = logging.getLogger("dawn")


def main(argv=None):
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    try:                                  # "DAWN training" in ps, top, nvidia-smi
        import setproctitle

        setproctitle.setproctitle("DAWN training")
    except ImportError:
        pass
    t = cfg.train
    # first: the process group, this rank's device (also made the default CUDA device)
    accelerator = build_accelerator(t)
    main_process, rank, world = (accelerator.is_main_process, accelerator.process_index,
                                 accelerator.num_processes)
    setup_logging(rank)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        resume = latest_checkpoint(output / "checkpoints", float(t.ema_decay) > 0)
    if main_process:
        show_config(cfg)
        log.info("global batch = %d GPUs x %d x accum %d = %d", world, t.batch_size, t.accum,
                 world * t.batch_size * t.accum)
        OmegaConf.save(cfg, output / "config.yaml")
        if cfg.wandb.enabled:
            # one W&B run per output folder: a resumed training continues the same curves
            identifier = output / "wandb_run_id"
            if not identifier.exists():
                identifier.write_text(uuid.uuid4().hex[:8])
            os.environ.update(WANDB_RUN_ID=identifier.read_text().strip(), WANDB_RESUME="allow",
                              WANDB_DIR=str(output))
    datasets = instantiate(cfg.data)             # configs/data -> dawn.data.builder.Datasets
    if main_process:
        if datasets.stats is not None:           # normalization statistics: into every export
            (output / "dataset_stats.json").write_text(json.dumps(datasets.stats, indent=1))
        if hasattr(datasets.train, "summary"):
            log.info("data: %s", datasets.train.summary())
    torch.manual_seed(int(t.seed))               # the same new weights on every rank
    model = instantiate(cfg.model, device=accelerator.device)    # configs/model
    if t.get("compile"):
        log.info("torch.compile (%s): %s", t.get("compile_mode", "default"),
                 ", ".join(model.compile_parts(t.get("compile_mode"))))
    # e.g. start from earlier exports. A resumed run too: its checkpoint holds only the
    # weights it trains (an older one, with the whole model, needs nothing else)
    if resume is None or not holds_model(resume):
        for message in model.initialize(cfg):
            if main_process:
                log.info(message)
    trainer = Trainer(model, datasets.train, datasets.val, cfg, accelerator,
                      extra_validation=datasets.extra_val)
    try:
        trainer.train()
        # the trainer resets the peak per log interval and keeps the run's own
        peak, reserved = (max(a, b) / 2**30 for a, b in zip(
            getattr(trainer, "peak_memory", (0, 0)),
            (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())))
        # every rank reports (a warning, so ranks > 0 show it too)
        log.log(logging.INFO if main_process else logging.WARNING,
                "PEAK_MEMORY rank=%d allocated=%.1fGiB reserved=%.1fGiB", rank, peak, reserved)
        if main_process and not cfg.probe:
            (output / "TRAINING_DONE").touch()
    finally:
        accelerator.end_training()


if __name__ == "__main__":
    main()
