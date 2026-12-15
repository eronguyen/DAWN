"""Score an export on a run's validation set, as training's validation does (same picks, same
seeds): action_l1 etc. over val.metric_samples task-balanced samples.

    python tools/val_export.py RUN/config.yaml EXPORT [group=option ...] [key=value ...]
    # the expert on the director's motion instead of the oracle's:
    python tools/val_export.py outputs/expert_ft/config.yaml \
        outputs/expert_ft/exports/step_005000 model.motion=predicted

RUN/config.yaml (the config a run saved) gives the model and the
data; overrides follow it. The export's director and expert are both loaded (the VAE stays
pretrained).
SWEEP="motion=predicted,motion_level=250,motion_guidance=1.5;motion_level=999" scores several
sampling settings on one model; the director's motion is computed once per batch.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dawn.config import load_config
from dawn.models.arch.dawn import SETTINGS
from dawn.validation import validate


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    config, export, overrides = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    cfg = load_config(["/tmp/_val_export", config, "data.latent_cache=null", "init=null",
                       "init_expert=null", *overrides])
    started = time.time()
    model = instantiate(cfg.model, device="cuda")
    model.load_export(torch.load(export / "model.pth", map_location="cpu", weights_only=True))
    validation = instantiate(cfg.data).val
    val = cfg.val
    base = dict({key: cfg.model[key] for key in SETTINGS}, train="expert")
    kinds = {"motion": str, "motion_level": int, "motion_guidance": float, "director_steps": int,
             "guidance": float}
    sweep = [dict(item.split("=") for item in entry.split(",") if item)
             for entry in os.environ.get("SWEEP", "").split(";") if entry] or [{}]
    for setting in sweep:
        setting = {key: kinds[key](value) for key, value in setting.items()}
        model.configure(**dict(base, **setting))
        payload = validate(model, validation, count=int(val.samples), steps=int(val.num_inference_steps),
                           images=False, metric_count=int(val.metric_samples) or None,
                           batch_size=int(val.batch_size), balance=str(val.balance), losses=False)
        result = {"export": str(export), "expert": OmegaConf.to_container(cfg.model.expert, resolve=True), "motion": model.motion,
                  "motion_level": model.motion_level, "motion_guidance": model.motion_guidance,
                  "director_steps": model.director_steps,
                  **{key.split("/")[-1]: value for key, value in payload.items()
                     if isinstance(value, float)}, "seconds": round(time.time() - started)}
        print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
