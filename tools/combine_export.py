"""An export from two: the director of one and the expert of another (their configs must agree
but for the expert's options, which come from the expert's export).

    python tools/combine_export.py DIRECTOR_EXPORT EXPERT_EXPORT OUT [DIRECTOR.pt EXPERT.pt]

The optional .pt files are live training weights (checkpoints/weights/step_N.pt) to use
instead of the exports' (EMA) weights.
"""

import json
import shutil
import sys
from pathlib import Path

import torch


def group(path, name):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[name]
    # as Dawn.policy_state: bf16, the SMILE codec's statistics in their own dtype
    return {k: v.to(v.dtype if k.startswith("smile.") else torch.bfloat16).contiguous()
            for k, v in state.items()}


def main():
    if len(sys.argv) not in (4, 6):
        sys.exit(__doc__)
    director_dir, expert_dir, out = (Path(p) for p in sys.argv[1:4])
    director_pt, expert_pt = (Path(p) for p in sys.argv[4:6]) if len(sys.argv) == 6 else (None, None)
    director_cfg = json.loads((director_dir / "config.json").read_text())
    expert_cfg = json.loads((expert_dir / "config.json").read_text())
    differ = sorted(k for k in set(director_cfg) | set(expert_cfg)
                    if k != "expert" and director_cfg.get(k) != expert_cfg.get(k))
    if differ:
        sys.exit(f"the exports' configs differ in {differ}")
    director = group(director_pt or director_dir / "model.pth", "director")
    expert = group(expert_pt or expert_dir / "model.pth", "expert")
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"director": director, "expert": expert}, out / "model.pth")
    (out / "config.json").write_text(json.dumps(dict(expert_cfg, combined_from={
        "director": str(director_pt or director_dir), "expert": str(expert_pt or expert_dir)}),
        indent=2) + "\n")
    shutil.copyfile(expert_dir / "dataset_stats.json", out / "dataset_stats.json")
    print("wrote", out, len(director), "director tensors,", len(expert), "expert tensors")


if __name__ == "__main__":
    main()
