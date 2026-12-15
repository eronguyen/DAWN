"""CALVIN long-horizon evaluation (1,000 chains of 5 instructions, 360 steps each), ported
from the paper's DAWN code (`inference.py`, `evaluation/calvin`).

    python -m evaluation.calvin run --checkpoint outputs/<run>/exports/step_050000 \
        --gpus 0,1,2,3 --lanes-per-gpu 2

Each lane holds one policy (training environment) and one persistent simulator process
(`--sim-python`, an environment with `calvin_env`: scripts/install_calvin_sim.sh). Receipts are written per chain; repeat
the command to resume. Reports average chain length, per-step success and mean latency
per predicted chunk.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dawn.log import set_title
from evaluation.calvin.common import HERE, ROOT, Progress, atomic_json
from evaluation.calvin.lane import lane
from evaluation.calvin.summary import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["run", "lane", "summary"])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sim-python", default=str(ROOT / "scripts/sim_python.sh"),
                        help="the simulator's Python (default: the one of scripts/install_calvin_sim.sh)")
    parser.add_argument("--sim-config", type=Path, default=HERE / "sim_config",
                        help="folder holding CALVIN's .hydra/merged_config.yaml (default: the copy here)")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--lanes-per-gpu", type=int, default=1)
    parser.add_argument("--num-sequences", type=int, default=1000)
    parser.add_argument("--record", type=int, default=0,
                        help="save observation / predicted-motion videos for the first N chains")
    parser.add_argument("--dense", action="store_true",
                        help="record every simulator step (30 fps) instead of one frame per "
                             "policy call (3 fps); the motion overlay is the current chunk's")
    parser.add_argument("--timeout", type=int, default=900)
    overridable = (("--num-inference-steps", int), ("--director-steps", int), ("--guidance", float),
                   ("--motion-level", int), ("--motion-guidance", float), ("--replan-steps", int),
                   ("--sequence-length", int))
    for name, kind in overridable:
        parser.add_argument(name, type=kind, help="override the export's config.json")
    parser.add_argument("--tasks", default=None,
                        help="comma-separated: only episodes whose first task is one of these")
    parser.add_argument("--eager", action="store_true",
                        help="run the sampler without CUDA-graph replay")
    parser.add_argument("--gpu", default="0", help=argparse.SUPPRESS)
    parser.add_argument("--lane", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--total-lanes", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "summary":
        return summarize(args.output)
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    if args.output is None:
        suffix = "" if args.num_sequences == 1000 else f"-{args.num_sequences}"
        args.output = args.checkpoint.parent.parent / f"eval-{args.checkpoint.name}{suffix}"
    if args.command == "lane":
        return lane(args)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.checkpoint / "config.json").read_text())
    overrides = {name[2:].replace("-", "_"): getattr(args, name[2:].replace("-", "_"))
                 for name, _ in overridable}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if args.eager:
        overrides["cuda_graph"] = False
    config.update(overrides)
    contract = {"benchmark": "calvin", "num_sequences": args.num_sequences, "config": config,
                **({"tasks": sorted(args.tasks.split(","))} if args.tasks else {}),
                "overrides": overrides, "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_bytes": (args.checkpoint / "model.pth").stat().st_size}
    path = args.output / "contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Output directory belongs to a different evaluation contract")
    atomic_json(path, contract)
    for directory in ("receipts", "logs"):
        (args.output / directory).mkdir(exist_ok=True)
    gpus = args.gpus.split(",")
    total = len(gpus) * args.lanes_per_gpu
    passthrough = sys.argv[2:] + ["--output", str(args.output)]
    processes = []
    try:
        for index in range(total):
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "evaluation.calvin", "lane", *passthrough,
                 "--gpu", gpus[index // args.lanes_per_gpu], "--lane", str(index),
                 "--total-lanes", str(total)],
                start_new_session=True, cwd=str(ROOT),
            ))
        progress, titled = Progress(args.output, args.num_sequences), 0.0
        while True:
            if time.monotonic() - titled > 10:
                set_title(progress.title())
                titled = time.monotonic()
            statuses = [process.poll() for process in processes]
            if any(status not in (None, 0) for status in statuses):
                raise RuntimeError("A lane failed; completed receipts are retained")
            if all(status == 0 for status in statuses):
                break
            time.sleep(0.5)
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    summarize(args.output)


if __name__ == "__main__":
    main()
