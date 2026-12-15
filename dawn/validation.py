"""Validation during training (rank 0): the held-out loss, the sampler's action error, the
director's flow metrics and W&B image panels."""

import numpy as np
import torch

from dawn.models.pixel_motion.utils import MAG_NORM, flow_arrows, flow_metrics, hsv_rgb_to_flow


def _uint8(image):
    """[3, H, W] in [-1, 1] -> uint8 [H, W, 3]."""
    return ((image.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def _panel(images, height):
    """Side by side at one height, 4 px white gaps."""
    from PIL import Image

    tiles = []
    for image in images:
        if image.shape[0] != height:
            width = round(image.shape[1] * height / image.shape[0])
            image = np.asarray(Image.fromarray(image).resize((width, height)))
        tiles += [image, np.full((height, 4, 3), 255, np.uint8)]
    return np.concatenate(tiles[:-1], axis=1)


def _grid(rows):
    """Rows of tiles stacked, 4 px white gaps, short rows padded with white."""
    rows = [_panel(row, row[0].shape[0]) for row in rows if row]
    width = max(row.shape[1] for row in rows)
    stacked = []
    for row in rows:
        row = np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0)), constant_values=255)
        stacked += [row, np.full((4, width, 3), 255, np.uint8)]
    return np.concatenate(stacked[:-1], axis=0)


def sample_panels(out, count, labels=None):
    """(uint8 panels, caption) of a sampler output (`Dawn.validation_sample`). Row 1: the
    observation; row 2: the true flow image | the director's (if sampled); row 3: the
    observation with the motion arrows of each tile of row 2. `labels`: key -> caption name."""
    names = {"input": "input", "target": "true flow", "target_prediction": "predicted flow",
             **(labels or {})}
    motions = [key for key in ("target", "target_prediction") if out.get(key) is not None]
    caption = " / ".join([names["input"], " | ".join(names[key] for key in motions),
                          "arrows: " + " | ".join(names[key] for key in motions)])
    flows = {key: hsv_rgb_to_flow((out[key].float() + 1) / 2, MAG_NORM) for key in motions}
    panels = []
    for index in range(count):
        observation = _uint8(out["input"][index])
        panels.append(_grid([[observation], [_uint8(out[key][index]) for key in motions],
                             [flow_arrows(observation, flows[key][index]) for key in motions]]))
    return panels, caption


BALANCES = ("task", "even")


def task_groups(dataset):
    """{task: sorted sample indices} from `dataset.sample_tasks()` (unlabelled samples left
    out), or None for a dataset without tasks."""
    if not hasattr(dataset, "sample_tasks"):
        return None
    groups = {}
    for index, task in enumerate(dataset.sample_tasks()):
        if task is not None:
            groups.setdefault(task, []).append(index)
    return {task: np.asarray(rows) for task, rows in sorted(groups.items())}


def validation_indices(dataset, count, balance="task"):
    """`count` samples, the same ones at every validation.

    task  round-robin over the tasks (sorted): sample i is task i % T, so any count >= T
          covers every task and the tasks differ by at most one sample; each task's picks
          are spread evenly over its windows (episodes and frames)
    even  spread evenly over the split (also the fallback for datasets without tasks)"""
    if balance not in BALANCES:
        raise ValueError(f"balance in {BALANCES}, got {balance!r}")
    groups = task_groups(dataset) if balance == "task" else None
    if not groups:
        return np.linspace(0, len(dataset) - 1, count).round().astype(int)
    tasks = list(groups)
    picks = [count // len(tasks) + (rank < count % len(tasks)) for rank in range(len(tasks))]
    chosen = {task: groups[task][((np.arange(n) + 0.5) / n * len(groups[task])).astype(int)]
              for task, n in zip(tasks, picks) if n}
    return np.asarray([chosen[tasks[i % len(tasks)]][i // len(tasks)] for i in range(count)], int)


def validation_batch(dataset, count, device, indices=None, balance="task"):
    indices = validation_indices(dataset, count, balance) if indices is None else indices
    items = [dataset[int(index)] for index in indices]
    return {key: torch.stack([item[key] for item in items]).to(device) for key in items[0]}


def _batch_metrics(model, batch, steps, seed, losses=True):
    """Metrics of one batch -> ({name: value}, the sampler's output). `losses` False: the
    sampler's metrics only (no training-loss pass)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    metrics = {}
    if losses:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, logs = model.training_loss(batch)
        metrics["val_loss"] = float(loss)
        metrics.update({key: float(value) for key, value in logs.items() if key.startswith("loss_")})
    out = model.validation_sample(batch, steps=steps, seed=seed)
    keep = ~batch["action_is_pad"].bool()[..., None]
    error = (out["action"] - batch["action"].float()).abs()
    metrics["action_l1"] = float((error * keep).sum() / keep.expand_as(error).sum())
    if out.get("target_prediction") is not None:
        truth = hsv_rgb_to_flow((out["target"] + 1) / 2)
        predicted = hsv_rgb_to_flow((out["target_prediction"].float() + 1) / 2)
        metrics.update({f"flow_{name}": value for name, value in flow_metrics(predicted, truth).items()})
    return metrics, out


@torch.no_grad()
def _sampled(model, dataset, indices, device, steps, seed, batch_size, metrics, losses=True):
    """Run `indices` in batches of `batch_size`: (size-weighted mean metrics or None, the
    sampler outputs concatenated over the batches)."""
    totals, outs = {}, []
    for number, start in enumerate(range(0, len(indices), batch_size)):
        chunk = indices[start:start + batch_size]
        batch = validation_batch(dataset, 0, device, chunk)
        if metrics:
            values, out = _batch_metrics(model, batch, steps, seed + number, losses)
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value * len(chunk)
        else:
            out = model.validation_sample(batch, steps=steps, seed=seed + number)
        outs.append({key: value for key, value in out.items() if value is not None})
    merged = {key: torch.cat([out[key] for out in outs]) for key in outs[0]}
    return ({key: value / len(indices) for key, value in totals.items()} if metrics else None), merged


@torch.no_grad()
def validate(model, dataset, *, count=8, steps=10, images=True, seed=1234, metric_count=None,
             batch_size=16, balance="task", losses=True):
    """Returns a W&B payload: `eval/*` scalars and, if `images`, `eval/samples` (one panel
    per sample, captioned by its task and instruction).

    `count` samples are shown as panels. The scalars are averaged over `metric_count`
    samples (default: the same `count`). Both sets are picked by `validation_indices`
    (`balance` "task": every task covered once count >= the number of tasks) and run in
    batches of `batch_size`; each batch is weighted by its size. The losses are taken with
    fixed noise, so the curves move only with the weights. The modules' train / eval modes
    and the random state of training are put back afterwards."""
    device = model.device
    cpu_state, cuda_state = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
    # each module's own mode: training the expert, the net is in eval and only the expert
    # trains (restoring the net's flag alone would leave the expert in eval)
    modes = {module: module.training for module in model.network.modules()}
    model.network.eval()
    try:
        payload = {}
        shown = validation_indices(dataset, count, balance)
        scored = shown if metric_count is None or metric_count <= count else \
            validation_indices(dataset, metric_count, balance)
        # the panels and the scalars come from the same samples unless metric_count is larger
        metrics, out = _sampled(model, dataset, scored, device, steps, seed, batch_size,
                                metrics=True, losses=losses)
        if images and scored is not shown:
            _, out = _sampled(model, dataset, shown, device, steps, seed, batch_size, metrics=False)
        tasks = dataset.sample_tasks() if hasattr(dataset, "sample_tasks") else None
        metrics["samples"] = float(len(scored))
        if tasks is not None:
            metrics["tasks"] = float(len({tasks[int(i)] for i in scored} - {None}))
        payload.update({f"eval/{key}": value for key, value in metrics.items()})
        if images:
            import wandb

            panels, caption = sample_panels(out, count, labels=model.panel_labels)
            # each panel captioned by its instruction (the layout is fixed per run)
            instruction = getattr(dataset, "instruction_at", None)
            def name(i):
                return f"{tasks[int(i)]}: " if tasks is not None and tasks[int(i)] else ""

            captions = ([f'{name(i)}"{instruction(int(i))}"' for i in shown] if instruction
                        else [caption] * len(panels))
            payload["eval/samples"] = [wandb.Image(panel, caption=text)
                                       for panel, text in zip(panels, captions)]
        return payload
    finally:
        for module, mode in modes.items():
            module.train(mode)
        torch.random.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state, device)
