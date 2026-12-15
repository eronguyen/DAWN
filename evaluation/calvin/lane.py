"""The policy side of one lane: loads the policy, starts the lane's simulator process
(simulator.py) and answers its observations with action chunks; writes a receipt per chain
and, for the first `--record` chains, a video."""

import json
import os
import subprocess
import tempfile
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

from evaluation.calvin.common import ROOT, Progress, atomic_json, pack, unpack
from evaluation.calvin.videos import (CHUNK_FPS, DENSE_FPS, END_HOLD_SECONDS, FAILURE_RGB,
                                      SUCCESS_RGB, video_frame)


class ChainVideo:
    """A recorded chain's video, written frame by frame (a dense chain has ~1,800) to a
    partial file that is renamed chain_{id}_{length}.mp4 once the chain is done."""

    def __init__(self, folder, chain, fps):
        self.folder, self.chain, self.fps, self.writer = folder, chain, fps, None
        self.partial = folder / f".partial_{chain:05d}.mp4"

    def add(self, frame, repeat=1):
        if self.writer is None:
            import imageio

            self.folder.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(self.partial, fps=self.fps)
        for _ in range(repeat):
            self.writer.append_data(frame)

    def finish(self, completed):
        if self.writer is not None:
            self.writer.close()
            self.partial.rename(self.folder / f"chain_{self.chain:05d}_{completed}.mp4")


def lane(args):
    import torch

    from dawn.log import set_title
    from dawn.policy import load_policy, observation_view

    torch.set_num_threads(2)
    torch.manual_seed(42)
    contract = json.loads((args.output / "contract.json").read_text())
    chains = [
        chain for chain in range(args.lane, contract["num_sequences"], args.total_lanes)
        if not (args.output / "receipts" / f"{chain:05d}.json").exists()
    ]
    if not chains:
        return
    progress = Progress(args.output, contract["num_sequences"])
    set_title(progress.title())
    policy = load_policy(args.checkpoint, device=f"cuda:{args.gpu}",
                         overrides=contract["overrides"])
    spec = dict(num_sequences=contract["num_sequences"], chains=chains,
                sequence_length=contract["config"]["sequence_length"],
                tasks=contract.get("tasks"),
                ep_len=contract["config"]["ep_len"], replan_steps=contract["config"]["replan_steps"],
                record=args.record, dense=args.dense,
                sim_config=str(args.sim_config.resolve()))
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.update(PYTHONPATH=str(ROOT), OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
                       EGL_VISIBLE_DEVICES=str(args.gpu))
    video_dir = args.output / "videos" / "by_id"   # by_task/ and by_length/: videos.py
    fps = DENSE_FPS if args.dense else CHUNK_FPS
    hold = round(END_HOLD_SECONDS * fps)
    flow_mag_norm = float(policy.config.get("flow_mag_norm", 64.0))
    latencies = []
    timings = {"encode": [], "model": [], "total": [], "text_miss": []}
    with tempfile.TemporaryDirectory(prefix="dawn-") as temp, \
            (args.output / "logs" / f"lane_{args.lane:02d}.log").open("a") as log:
        socket = str(Path(temp) / "sim.sock")
        with Listener(socket, family="AF_UNIX") as listener:
            listener._listener._socket.settimeout(args.timeout)
            process = subprocess.Popen(
                [args.sim_python, "-m", "evaluation.calvin.simulator", socket, json.dumps(spec)],
                env=environment, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            try:
                with listener.accept() as conn:
                    video, started, shown_target = None, time.monotonic(), None
                    while True:
                        if not conn.poll(args.timeout):
                            raise TimeoutError("Simulator response timeout; inspect the lane log")
                        message = conn.recv()
                        if message[0] == "done":
                            break
                        if message[0] == "error":
                            raise RuntimeError(message[1])
                        if message[0] == "result":
                            _, chain, result = message
                            if video is not None:   # named by chain id and success length
                                video.finish(result["completed"])
                            result.update(chain=chain, elapsed_seconds=time.monotonic() - started,
                                          latencies=latencies[-64:], timings=timings)
                            atomic_json(args.output / "receipts" / f"{chain:05d}.json", result)
                            print(json.dumps({"chain": chain, "completed": result["completed"]}),
                                  flush=True)
                            set_title(progress.title())
                            video, started, shown_target = None, time.monotonic(), None
                            timings = {key: [] for key in timings}
                            continue
                        if message[0] == "subtask_end":
                            _, chain, _, success, instruction, static, gripper = message
                            if chain < args.record:
                                pixels = observation_view(policy.config, unpack(static),
                                                          unpack(gripper))
                                end = video_frame(pixels, shown_target, instruction,
                                                  SUCCESS_RGB if success else FAILURE_RGB,
                                                  flow_mag_norm)
                                video.add(end, repeat=hold)
                            continue
                        if message[0] == "frame":   # --dense: a step between policy calls
                            _, chain, instruction, static, gripper = message
                            pixels = observation_view(policy.config, unpack(static), unpack(gripper))
                            video.add(video_frame(pixels, shown_target, instruction,
                                                  flow_mag_norm=flow_mag_norm))
                            continue
                        _, static, gripper, state, instruction, seed = message
                        record = (seed // 1_000_000) < args.record
                        text_miss = instruction not in policy._text
                        action = policy.predict(unpack(static), unpack(gripper), unpack(state),
                                                instruction, seed, visualize=record)
                        latencies.append(policy.last["latency_seconds"])
                        # per call: encode = the inputs (+ text on a cache miss), model = the
                        # sampler (DINO, VAE, the director's steps, the expert's steps)
                        timings["encode"].append(policy.last.get("encode_seconds"))
                        timings["model"].append(policy.last.get("forward_seconds"))
                        timings["total"].append(policy.last["latency_seconds"])
                        timings["text_miss"].append(text_miss)
                        if record:
                            if video is None:
                                video = ChainVideo(video_dir, seed // 1_000_000, fps)
                            shown_target = policy.last.get("target_image")
                            video.add(video_frame(policy.last["input"], shown_target,
                                                  instruction, flow_mag_norm=flow_mag_norm))
                        conn.send(("action", pack(action.astype(np.float32))))
                process.wait(timeout=60)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
