"""The run config: composed by Hydra from the groups of configs (config.yaml lists them).

    OUTPUT [group=option ...] [key=value ...] [RUN/config.yaml ...]

`model` and `data` name what a run trains and on what by `_target_` (train.py instantiates
them); `train`, `val`, `wandb` are the trainer's.
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[1] / "configs"     # the repository's
USAGE = __doc__


def compose_config(overrides=()):
    """The config Hydra composes from configs (config.yaml and its groups) with these
    overrides (`group=option`, `key=value`), as a plain OmegaConf config."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(config_name="config", overrides=list(overrides))
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))   # not in struct mode


def load_config(argv):
    """OUTPUT [group=option ...] [key=value ...] [RUN/config.yaml ...] -> the run config.

    The overrides are Hydra's (configs/config.yaml lists the groups). A yaml file is a
    whole run config saved earlier (OUTPUT/config.yaml): it is merged on
    top of the composed config, and the key=value overrides once more on top of it; a
    group=option override cannot change a saved config and is refused with one."""
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        sys.exit(0 if argv else 2)
    output, rest = argv[0], argv[1:]
    overrides = [a for a in rest if "=" in a]
    files = [a for a in rest if "=" not in a]
    cfg = compose_config(overrides)
    for name in files:
        if not Path(name).is_file():
            raise FileNotFoundError(
                f"{name}: not a config file. Presets are config groups: e.g. stage=expert "
                f"model/motion_input=latent (see {CONFIGS / 'config.yaml'})")
        cfg = OmegaConf.merge(cfg, OmegaConf.load(name))
    if files:
        groups = {path.name for path in CONFIGS.iterdir() if path.is_dir()}
        keys = [a.lstrip("+") for a in overrides if not a.startswith("~")]
        chosen = [a for a in keys if a.split("=")[0].split("/")[0] in groups
                  and "." not in a.split("=")[0]]
        if chosen:
            raise ValueError(f"{' '.join(chosen)}: a group option cannot change the saved config "
                             f"{' '.join(files)}; give single keys (e.g. model.motion=predicted)")
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(keys))
    cfg.output = str(Path(output).resolve())
    if cfg.wandb.enabled is None:
        cfg.wandb.enabled = not cfg.probe
    if cfg.wandb.name is None:
        cfg.wandb.name = Path(cfg.output).name
    if cfg.probe:
        cfg.train.max_steps, cfg.train.save_every, cfg.val.every = int(cfg.probe), 0, 0
    OmegaConf.resolve(cfg)               # last: the groups refer to each other (${data.k}, ...)
    return cfg
