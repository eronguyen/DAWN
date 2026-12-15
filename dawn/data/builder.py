"""The datasets of a run, built from the `data` config group (its `_target_` is
`build_datasets`): a data folder, more folders joined in, and the held-out splits that
validation reads. Each folder is read by its own dataset class: `EpisodeDataset`
(dawn/data/episode.py, e.g. DROID) or a subclass (`CalvinFrameDataset`, dawn/data/calvin/frame.py)."""

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from torch.utils.data import Dataset

from dawn.data.common.sample import proprio_stats
from dawn.data.episode import EpisodeDataset, JointDataset
from dawn.models.encoder.clip import TEXT_DIM, TEXT_LEN


@dataclass
class Datasets:
    """What train.py needs of the data."""
    train: Dataset
    val: Dataset | None = None
    extra_val: list = field(default_factory=list)   # [(name, dataset)]: logged as eval_<name>/*
    stats: dict | None = None                       # root's normalization statistics (exports)


def _factory(dataset):
    """A dataset class with its own options: a `functools.partial` (Hydra `_partial_: true`),
    a class, or None (EpisodeDataset)."""
    if dataset is None:
        return partial(EpisodeDataset)
    return dataset if isinstance(dataset, partial) else partial(dataset)


def _folder(entry):
    """A `data.extra` entry: a folder (read with EpisodeDataset) or {root, dataset}."""
    if isinstance(entry, (str, Path)):
        return str(entry), _factory(None)
    return str(entry["root"]), _factory(entry.get("dataset"))


def build_datasets(*, root="data/calvin_play_v2", dataset=None, extra=(), latent_cache=None,
                   layout="pair", image_size=256, k=10, action_horizon=10, action_offset=0,
                   paraphrase=True, slot_dropout=0.15, colour_jitter=None, tasks=None,
                   val_every=1, proprio=None):
    """The keys are the `data` group's (configs/data). Augmentation is the datasets' own
    (dawn/data/common/sample.py); `colour_jitter` (not in the configs) overrides the jitter
    ranges, e.g. `+data.colour_jitter.hue=[0,0]`. `root` and every `extra` folder is a
    data folder (docs/dataset.md) with its own statistics, annotations and text cache, read by
    its `dataset` (class + its own options; default EpisodeDataset); they are trained as one
    concatenation. Validation (`val_every` > 0) reads `<root>/validation` and, for an extra
    folder that has one, its `validation/` (logged as eval_<name>/*): with the class's
    held-out options (`HELD_OUT`), no augmentation or paraphrase. `proprio`: the proprio
    columns every folder reads (dawn/data/common/sample.py; None: the stored [6:14]).
    `latent_cache` (dawn/scripts/encode_latents.py) is `root`'s only, so not with `extra`."""
    base = dict(target="flow", k=k, action_horizon=action_horizon, action_offset=action_offset,
                  paraphrase=paraphrase, slot_dropout=slot_dropout, image_size=image_size,
                  layout=layout, text_shape=(TEXT_LEN, TEXT_DIM), proprio=proprio,
                  colour_jitter=dict(colour_jitter) if colour_jitter else None)
    common = dict(base)
    if latent_cache and extra:         # one cache holds one folder's sessions
        raise ValueError("data.latent_cache is one folder's cache; it cannot be combined with "
                         "data.extra (train joint data without it: the motion is computed online)")
    if latent_cache:                   # the expert on precomputed latents: no frame pair
        common.update(target="none", latent_cache=latent_cache)
    folders = [(str(root), _factory(dataset))] + [_folder(entry) for entry in extra or []]
    parts = []
    for index, (folder, make) in enumerate(folders):
        options = dict(common)
        if index == 0 and tasks:
            options["tasks"] = sorted(tasks)
        parts.append((Path(folder).name, make(folder, **options)))
    train = parts[0][1] if len(parts) == 1 else JointDataset(parts)
    stats = proprio_stats(root, proprio)
    if int(val_every) <= 0:
        return Datasets(train, stats=stats)
    if not (Path(root) / "validation" / "manifest.json").exists():
        raise FileNotFoundError(f"{root}/validation: no validation split (prepare it, see "
                                "docs/dataset.md), or set val.every=0")
    held_out = dict(base, paraphrase=False, augment=False, split="validation")

    def validation(folder, make):       # the class alone: its training options do not apply
        return make.func(folder, **held_out, **make.func.HELD_OUT)

    main = validation(*folders[0])
    others = [(Path(folder).name, validation(folder, make)) for folder, make in folders[1:]
              if (Path(folder) / "validation" / "manifest.json").exists()]
    return Datasets(train, main, others, stats)
