"""An init export for a latent expert with motion levels that is exactly an obs-only expert:
the obs-only expert's weights, its motion_in conv widened from the observation latent (4
channels) to [observation latent | motion latent] (8) with zero weights on the motion half,
plus a director from another export. The level embedding (missing here) starts at zero, so
the new model's actions equal the obs-only expert's whatever the motion and its level.

    python tools/expand_obs_expert.py OBS_EXPORT DIRECTOR_EXPORT OUT
"""

import json
import shutil
import sys
from pathlib import Path

import torch


def main():
    obs, director, out = (Path(p) for p in sys.argv[1:4])
    expert = torch.load(obs / "model.pth", map_location="cpu", weights_only=True)["expert"]
    weight = expert["motion_in.weight"]                     # [dim, 4, p, p]
    if weight.shape[1] != 4:
        raise ValueError(f"expected a 4-channel obs-only motion_in, got {tuple(weight.shape)}")
    expert["motion_in.weight"] = torch.cat([weight, torch.zeros_like(weight)], dim=1)
    state = {"director": torch.load(director / "model.pth", map_location="cpu",
                                    weights_only=True)["director"], "expert": expert}
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "model.pth")
    config = json.loads((director / "config.json").read_text())
    obs_config = json.loads((obs / "config.json").read_text())
    config["expert"] = dict(obs_config["expert"], motion_input="latent")    # same class and sizes
    config["combined_from"] = {"director": str(director), "expert": str(obs),
                               "note": "obs-only expert, motion_in widened 4 -> 8 (motion half 0)"}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copy(obs / "dataset_stats.json", out / "dataset_stats.json")
    print(f"wrote {out}: motion_in {tuple(weight.shape)} -> {tuple(expert['motion_in.weight'].shape)}")


if __name__ == "__main__":
    main()
