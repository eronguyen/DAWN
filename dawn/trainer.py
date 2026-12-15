"""The training loop (reduced from NowWAM's `Wan22Trainer`, Apache-2.0, see LICENSE.Apache-2.0).

Accelerate with DDP, bf16 autocast. Constant learning rate after a linear warmup. Gradient
accumulation, clipping, an EMA of the trainable weights (on the main process), and checkpoints:

    <output>/checkpoints/weights/step_N.pt       the weights the run trains (fp32)
    <output>/checkpoints/weights/ema_step_N.pt   EMA of the trainable weights (EMA on)
    <output>/checkpoints/state/step_N/           accelerate state (optimizer, scheduler, RNG)
                                                 + trainer_state.json, written last

A checkpoint holds what training changes, not the frozen modules: on resume the model is
built and initialized as in a fresh run (pretrained weights, `initialize`), then takes its
trained weights from step_N.pt. (Checkpoints written before this, with the whole model in
state/step_N/model.safetensors, still resume: from that file, without `initialize`.)

Only the latest checkpoint is kept. A run resumes from the latest complete one, including
the position in the epoch. With every checkpoint the model also writes its export,
<output>/exports/step_N/ (+ the run's dataset_stats.json).

What the trainer asks of a model (an nn.Module; dawn/models/arch/dawn.py is one):

    trainable_parameters()            the parameters to optimize; sets train / eval modes
    forward(batch) -> (loss, logs)    logs: {name: number or 0-dim tensor (kept on its device:
                                      no host sync per step)}, averaged over the ranks
    save_checkpoint(path, step)       the weights of a checkpoint: what this run trains
    load_checkpoint(path)             ... and back, on resume (every rank)
    initialize(cfg) -> [messages]     a run's start, resumed or not (e.g. from earlier
                                      exports): everything a checkpoint does not hold
    evaluate(dataset, val, extra, images) -> {name: value}    validation (rank 0), logged
    export(directory, cfg, ema)       what inference loads; `ema`: {parameter name: tensor}
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from torch.utils.data import DataLoader, Sampler

from dawn.log import duration, set_title

log = logging.getLogger("dawn")


# --------------------------------------------------------------------------- seeding / data
def rank():
    return int(os.environ.get("RANK", "0"))


def seed_everything(seed):
    """Seed this process (seed + rank); returns the DataLoader's worker seeding function."""
    process_seed = int(seed) + rank()
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
    return seed_worker


def seed_worker(worker_id):
    """Distinct streams per (rank, worker); datasets draw from `torch.initial_seed()`."""
    base_seed = torch.initial_seed() - worker_id
    sequence = np.random.SeedSequence([base_seed, worker_id, rank()])
    np.random.seed(sequence.generate_state(4))
    torch_seed, random_seed, _ = sequence.spawn(3)
    torch.manual_seed(torch_seed.generate_state(1, dtype=np.uint64)[0])
    random.seed((random_seed.generate_state(2, dtype=np.uint64).astype(list) * [1 << 64, 1]).sum())


class ResumableEpochSampler(Sampler[int]):
    """A seeded permutation per epoch (the same on every rank; accelerate shards it, and its
    prepared loader calls `set_epoch`), which can skip the batches of an epoch that a resumed
    run has already seen."""

    def __init__(self, dataset, seed, batch_size, num_processes):
        self.dataset, self.seed = dataset, int(seed)
        self.batch_size, self.num_processes = int(batch_size), int(num_processes)
        self.epoch, self.skip_batches = 0, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        return iter(indices[self.skip_batches * self.batch_size * self.num_processes:])

    def __len__(self):
        return len(self.dataset)


def holds_model(state):
    """An older checkpoint: its accelerate state has the whole model (frozen modules too)."""
    return (Path(state) / "model.safetensors").exists()


def latest_checkpoint(checkpoints, ema=False):
    """The latest complete state directory (trainer_state.json is written last), or None."""
    for state in sorted(Path(checkpoints, "state").glob("step_*"), reverse=True):
        names = [f"{state.name}.pt"] + ([f"ema_{state.name}.pt"] if ema else [])
        if (state / "trainer_state.json").exists() and all(
                Path(checkpoints, "weights", name).exists() for name in names):
            return state
    return None


# --------------------------------------------------------------------------- trainer
def build_accelerator(train):
    """The run's Accelerator (`train`: the config's section): DDP over the launched
    processes, bf16 autocast, gradient accumulation. Created first in a run, so that
    everything after it reads the rank, the device and the process count from it."""
    return Accelerator(
        gradient_accumulation_steps=int(train.accum), mixed_precision="bf16",
        step_scheduler_with_optimizer=False,
        # rank 0 validates / saves alone; slow NFS or a long validation must not trip the
        # NCCL watchdog (default 10 min) of the ranks waiting at the barrier
        kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=True),
                         InitProcessGroupKwargs(timeout=datetime.timedelta(
                             minutes=float(train.get("dist_timeout_min", 60))))],
    )


class Trainer:
    """cfg: the run config (configs): its `train`, `val`, `wandb` sections,
    `output` and `probe`. `accelerator`: `build_accelerator(cfg.train)`. `extra_validation`:
    [(name, dataset)], more held-out sets."""

    def __init__(self, model, dataset, val_dataset, cfg, accelerator, extra_validation=()):
        t = cfg.train
        self.extra_validation = list(extra_validation)
        self.model, self.dataset, self.val_dataset, self.cfg = model, dataset, val_dataset, cfg
        self.output = Path(cfg.output)
        self.batch_size, self.max_steps = int(t.batch_size), int(t.max_steps)
        self.log_every, self.save_every = int(t.log_every), int(t.save_every)
        self.eval_every = int(cfg.val.every)
        self.max_grad_norm = float(t.max_grad_norm)
        self.save_final = not cfg.probe
        acc = self.accelerator = accelerator
        log.info("accelerate: %s, %d processes, accumulation %d", acc.distributed_type,
                 acc.num_processes, int(t.accum))
        worker_init = seed_everything(int(t.seed))
        for name, data in (("train", dataset), ("validation", val_dataset)):
            if data is not None:
                lengths = acc.gather(torch.tensor([len(data)], device=acc.device)).tolist()
                if len(set(lengths)) != 1:
                    raise RuntimeError(f"{name} dataset length differs across ranks: {lengths}")

        parameters = model.trainable_parameters()
        if not parameters:
            raise ValueError("No trainable parameters")
        # fused: one kernel per update for all the tensors (on CUDA; a resumed run keeps the
        # implementation of its checkpoint's optimizer state)
        self.optimizer = torch.optim.AdamW(parameters, lr=float(t.lr), betas=(0.9, 0.95),
                                           weight_decay=float(t.weight_decay),
                                           fused=acc.device.type == "cuda")
        self.sampler = ResumableEpochSampler(dataset, int(t.seed), self.batch_size,
                                             acc.num_processes)
        workers = int(t.workers)
        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=self.sampler,
                            num_workers=workers, pin_memory=torch.cuda.is_available(),
                            worker_init_fn=worker_init,
                            **(dict(prefetch_factor=2, persistent_workers=True) if workers else {}))
        warmup = max(int(t.warmup), 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda update: min(float(update) / warmup, 1.0))
        self.model, self.optimizer, self.loader, self.scheduler = acc.prepare(
            model, self.optimizer, loader, scheduler)
        self.optimizer.zero_grad(set_to_none=True)
        # accelerate's state without the model (it would write every frozen module too): the
        # trained weights are the model's own file, weights/step_N.pt
        acc.register_save_state_pre_hook(lambda models, weights, output_dir: weights.clear())
        acc.register_load_state_pre_hook(
            lambda models, input_dir: None if holds_model(input_dir) else models.clear())

        self.checkpoints = self.output / "checkpoints"
        self.weights_dir, self.state_dir = self.checkpoints / "weights", self.checkpoints / "state"
        for directory in (self.weights_dir, self.state_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.global_step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.wandb_run = None
        if cfg.wandb.enabled and acc.is_main_process:
            import wandb

            from omegaconf import OmegaConf

            group = cfg.wandb.group or None
            # the merged run config (as OUTPUT/config.yaml) + what the launch decided: W&B's
            # config panel, filterable and comparable across runs; a resumed run updates it
            config = OmegaConf.to_container(cfg, resolve=True)
            config["launch"] = {"processes": acc.num_processes, "accum": int(t.accum),
                                "global_batch": int(t.batch_size) * acc.num_processes * int(t.accum)}
            self.wandb_run = wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project,
                                        name=cfg.wandb.name, group=group, mode="online",
                                        dir=str(self.output), config=config)
            self.wandb_run.config.update(config, allow_val_change=True)
        self.ema_decay = float(t.ema_decay)
        self.ema_device = str(t.ema_device)
        resume = latest_checkpoint(self.checkpoints, self.ema_decay > 0)
        if resume is not None:
            self.load_state(resume)
        self.ema = self._init_ema()
        log.info("train samples %d, validation samples %d", len(dataset),
                 len(val_dataset) if val_dataset is not None else 0)

    # ------------------------------------------------------------------ helpers
    def unwrapped(self):
        return self.accelerator.unwrap_model(self.model)

    def log_wandb(self, payload):
        if self.wandb_run is not None:
            self.wandb_run.log(payload, step=self.global_step)

    @torch.no_grad()
    def evaluate(self):
        """The model's validation (rank 0), every `val.every` steps: logged and sent to W&B."""
        if not self.accelerator.is_main_process:
            return
        payload = self.unwrapped().evaluate(self.val_dataset, self.cfg.val,
                                            extra=self.extra_validation,
                                            images=self.wandb_run is not None)
        log.info("[val] step=%d %s", self.global_step, " ".join(
            f"{key.split('/')[-1]}={value:.4f}" for key, value in payload.items()
            if isinstance(value, float)))
        self.log_wandb(payload)

    def after_checkpoint(self, tag):
        """exports/step_N: the model's export (of the EMA weights if on, else the live ones)."""
        if self.accelerator.is_main_process:
            ema = {}
            if self.ema_decay > 0:
                ema = torch.load(self.weights_dir / f"ema_{tag}.pt", map_location="cpu",
                                 mmap=True, weights_only=True)
            destination = self.output / "exports" / tag
            destination.mkdir(parents=True, exist_ok=True)
            self.unwrapped().export(destination, self.cfg, ema)
            stats = self.output / "dataset_stats.json"
            if stats.exists():
                shutil.copyfile(stats, destination / "dataset_stats.json")
            log.info("export (%s): %s", "EMA" if self.ema_decay > 0 else "live weights", destination)
        self.accelerator.wait_for_everyone()

    # ------------------------------------------------------------------ EMA
    def _init_ema(self):
        """An fp32 shadow of every trainable weight, on the main process ({} on the others,
        None with EMA off). Restored from ema_step_N.pt on resume."""
        if self.ema_decay <= 0:
            return None
        if not self.accelerator.is_main_process:
            return {}
        trainable = {name: p for name, p in self.unwrapped().named_parameters() if p.requires_grad}
        source = trainable
        if self.global_step > 0:
            path = self.weights_dir / f"ema_step_{self.global_step:06d}.pt"
            if not path.exists():
                raise FileNotFoundError(f"Resuming needs the EMA of step {self.global_step}: {path}")
            source = torch.load(path, map_location="cpu")
            if set(source) != set(trainable):
                raise RuntimeError("EMA checkpoint does not match the trainable weights")
        log.info("EMA %.5f of %d tensors on %s", self.ema_decay, len(trainable), self.ema_device)
        return {name: source[name].detach().float().to(self.ema_device).clone() for name in trainable}

    @torch.no_grad()
    def ema_decay_at(self, step):
        """The EMA's decay after `step` updates: min(ema_decay, (1 + step) / (10 + step)), so
        the average follows the model early instead of keeping its initial weights (with
        0.9999 and no warm-up, 78% of the EMA at 2.5k updates would still be the start)."""
        return min(self.ema_decay, (1.0 + step) / (10.0 + step))

    def _update_ema(self):
        if self.ema:
            decay = self.ema_decay_at(self.global_step)
            for name, p in self.unwrapped().named_parameters():
                if name in self.ema:
                    self.ema[name].mul_(decay).add_(
                        p.detach().float().to(self.ema_device), alpha=1.0 - decay)

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self):
        acc, tag = self.accelerator, f"step_{self.global_step:06d}"
        acc.wait_for_everyone()
        if acc.is_main_process:
            self.unwrapped().save_checkpoint(self.weights_dir / f"{tag}.pt", step=self.global_step)
            if self.ema is not None:
                temporary = self.weights_dir / f"ema_{tag}.pt.partial"
                torch.save({name: value.cpu() for name, value in self.ema.items()}, temporary)
                os.replace(temporary, self.weights_dir / f"ema_{tag}.pt")
        acc.wait_for_everyone()
        state_path = self.state_dir / tag
        state_path.mkdir(parents=True, exist_ok=True)
        acc.save_state(output_dir=str(state_path))
        acc.wait_for_everyone()
        if acc.is_main_process:
            (state_path / "trainer_state.json").write_text(json.dumps(
                {"global_step": self.global_step, "epoch": self.epoch,
                 "batch_in_epoch": self.batch_in_epoch}, indent=2))
            for path in self.state_dir.iterdir():         # keep the latest only
                if path.is_dir() and path.name != tag and re.fullmatch(r"step_\d+", path.name):
                    shutil.rmtree(path)
            for path in self.weights_dir.iterdir():
                if path.name not in (f"{tag}.pt", f"ema_{tag}.pt") and re.fullmatch(
                        r"(ema_)?step_\d+\.pt", path.name):
                    path.unlink()
            log.info("checkpoint %s", state_path)
        acc.wait_for_everyone()
        self.after_checkpoint(tag)

    def load_state(self, state_dir):
        self.accelerator.load_state(input_dir=str(state_dir))
        if not holds_model(state_dir):
            self.unwrapped().load_checkpoint(self.weights_dir / f"{Path(state_dir).name}.pt")
        progress = json.loads((Path(state_dir) / "trainer_state.json").read_text())
        self.global_step = int(progress["global_step"])
        self.epoch, self.batch_in_epoch = int(progress["epoch"]), int(progress["batch_in_epoch"])
        self.sampler.epoch, self.sampler.skip_batches = self.epoch, self.batch_in_epoch
        # accelerate's loader calls sampler.set_epoch(loader.iteration) on every iter(); its
        # counter is not restored by load_state (the original trainer resumed with epoch 0's
        # permutation)
        if hasattr(self.loader, "iteration"):
            self.loader.iteration = self.epoch
        log.info("resumed from %s: step %d, epoch %d, batch %d", state_dir, self.global_step,
                 self.epoch, self.batch_in_epoch)

    # ------------------------------------------------------------------ logging
    def _reset_interval(self):
        """Start a log interval: the metric sums, the step count and time, the memory peak."""
        self._sums, self._micro, self._grad_norm, self._updates = {}, 0, 0.0, 0
        self._interval = (self.global_step, time.perf_counter())
        if torch.cuda.is_available():
            self.peak_memory = (
                max(getattr(self, "peak_memory", (0, 0))[0], torch.cuda.max_memory_allocated()),
                max(getattr(self, "peak_memory", (0, 0))[1], torch.cuda.max_memory_reserved()))
            torch.cuda.reset_peak_memory_stats()

    def _accumulate(self, metrics):
        """Add one micro-batch's metrics (tensors or floats) to the interval's sums, on device."""
        for key, value in metrics.items():
            value = torch.as_tensor(value, dtype=torch.float32, device=self.accelerator.device)
            self._sums[key] = self._sums.get(key, 0.0) + value.detach().reshape(())
        self._micro += 1

    def _log_interval(self):
        """[train]: the interval's mean metrics over every micro-batch of every rank, the mean
        grad norm, its speed, and mem = the interval's peak allocated memory (max over ranks)."""
        acc = self.accelerator
        keys = sorted(self._sums)
        device = acc.device
        values = torch.stack([self._sums[k] for k in keys] + [
            torch.as_tensor(v, dtype=torch.float32, device=device).reshape(())
            for v in (self._micro, self._grad_norm, self._updates)])
        totals = acc.reduce(values, "sum") if acc.num_processes > 1 else values
        memory = torch.tensor([float(torch.cuda.max_memory_allocated()) if torch.cuda.is_available()
                               else 0.0], device=device)
        memory = float(acc.gather(memory).max()) / 2**30
        micro, grad_sum, updates = (float(x) for x in totals[len(keys):])
        metrics = {k: float(v) / max(micro, 1.0) for k, v in zip(keys, totals[:len(keys)])}
        grad_norm = grad_sum / max(updates, 1.0)
        start_step, start_time = self._interval
        speed = (self.global_step - start_step) / max(time.perf_counter() - start_time, 1e-6)
        eta = int((self.max_steps - self.global_step) / max(speed, 1e-9))
        set_title(f"dawn-train {self.global_step}/{self.max_steps} {speed:.2f}it/s "
                  f"eta {duration(eta)} {self.output.name} rank{acc.process_index}")
        if acc.is_main_process:
            lr = float(self.optimizer.param_groups[0]["lr"])
            log.info("[train] epoch=%d step=%d/%d %s lr=%.2e mem=%.1fG %.2f step/s "
                     "eta=%02d:%02d:%02d", self.epoch, self.global_step, self.max_steps,
                     " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), lr, memory, speed,
                     eta // 3600, eta % 3600 // 60, eta % 60)
            self.log_wandb({**{f"train/{k}": v for k, v in metrics.items()},
                            "train/grad_norm": grad_norm, "train/lr": lr,
                            "performance/steps_per_sec": speed,
                            "performance/samples_per_sec":
                                speed * self.batch_size * acc.num_processes,
                            "performance/memory_gib": memory})
        self._reset_interval()

    # ------------------------------------------------------------------ loop
    def train(self):
        acc = self.accelerator
        # val.at_start: a fresh run validates before its first update
        if self.cfg.val.at_start and self.global_step == 0 and self.eval_every > 0 \
                and self.val_dataset is not None:
            self.evaluate()
            acc.wait_for_everyone()
        self.unwrapped().trainable_parameters()
        data = iter(self.loader)
        self._reset_interval()
        while self.global_step < self.max_steps:
            try:
                sample = next(data)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch, self.batch_in_epoch = self.epoch + 1, 0
                self.sampler.skip_batches = 0
                data = iter(self.loader)
                continue
            with acc.accumulate(self.model):
                with acc.autocast():
                    loss, logs = self.model(sample)
                acc.backward(loss)
                self._accumulate({"loss": loss.detach().float(), **logs})
                if not acc.sync_gradients:
                    continue
                grad_norm = acc.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                if not acc.optimizer_step_was_skipped:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.ema is not None and not acc.optimizer_step_was_skipped:
                    self._update_ema()
                self.global_step += 1
                # on device, no host sync per step
                self._grad_norm = self._grad_norm + torch.as_tensor(
                    grad_norm, dtype=torch.float32, device=acc.device).detach()
                self._updates += 1
                if self.log_every > 0 and self.global_step % self.log_every == 0:
                    self._log_interval()        # every rank: the gather is collective
                if self.eval_every > 0 and self.val_dataset is not None \
                        and self.global_step % self.eval_every == 0:
                    self.evaluate()
                    acc.wait_for_everyone()
                    self._interval = (self.global_step, time.perf_counter())   # not in step/s
                done = self.global_step >= self.max_steps
                if (self.save_every > 0 and self.global_step % self.save_every == 0) or (
                        done and self.save_final):
                    self.save_checkpoint()
                    self._interval = (self.global_step, time.perf_counter())
        if self.wandb_run is not None:
            self.wandb_run.finish()
