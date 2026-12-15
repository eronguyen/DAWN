"""Latency of a CALVIN export, one policy alone on one GPU (no simulator, no other lanes).

    python tools/bench_policy.py EXPORT [--device cuda:0] [--calls 200] [--eager]
        [--breakdown]

Times `DawnPolicy.predict` on synthetic simulator frames (seeded, a fresh seed per call, the
instruction cached as in the eval) and, with --breakdown, the stages of the sampler (DINO,
VAE encode, expert encoder, the action steps) eagerly. With the CUDA graph (default unless
--eager) it also checks the graph's chunk against the eager one on the same inputs.
"""

import argparse
import statistics
import time

import numpy as np
import torch

from dawn.policy import load_policy


def frames(rng):
    static = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
    gripper = rng.integers(0, 256, (84, 84, 3), dtype=np.uint8)
    state = rng.standard_normal(15).astype(np.float32) * 0.1
    return static, gripper, state


def summary(name, seconds):
    ms = sorted(1000 * s for s in seconds)
    print(f"{name:<22} mean {statistics.mean(ms):7.2f} ms  median {statistics.median(ms):7.2f}"
          f"  p90 {ms[int(0.9 * (len(ms) - 1))]:7.2f}  n={len(ms)}", flush=True)


def timed(device, fn):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - start


def breakdown(policy, calls):
    """Stages of `Dawn.sample`, eager, under the policy's autocast."""
    net, cfg, device = policy.net, policy.config, policy.device
    height, width = policy.image_size
    observation = torch.rand(1, 3, height, width, device=device) * 2 - 1
    hidden = policy.text_encoder("open the drawer")[0][None]
    proprio = torch.zeros(1, cfg["proprio_dim"], device=device)
    noise = torch.randn(1, cfg["action_horizon"], cfg["action_dim"], device=device)
    stages = {k: [] for k in ("dino", "vae_encode", "expert_encode", "action_steps", "director")}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=policy.dtype):
        for i in range(calls + 5):
            tokens, t_dino = timed(device, lambda: net.observe(observation))
            latent, t_vae = timed(device, lambda: net.director.encode(observation))
            motion, t_dir = None, None
            if net.uses_motion:
                motion_noise = torch.randn(1, 4, height // 8, width // 8, device=device)
                motion, t_dir = timed(device, lambda: net.predict_motion(
                    observation, hidden, tokens, motion_noise, steps=cfg["director_steps"]))
            context, t_enc = timed(device, lambda: net.context(
                hidden, tokens, motion, proprio, observation, observation_latent=latent))
            _, t_act = timed(device, lambda: net.expert.sample(
                context, noise, steps=cfg["num_inference_steps"]))
            if i >= 5:
                for key, value in zip(stages, (t_dino, t_vae, t_enc, t_act, t_dir)):
                    if value is not None:
                        stages[key].append(value)
    for key, values in stages.items():
        if values:
            summary(f"  {key}", values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--breakdown", action="store_true")
    args = parser.parse_args()

    overrides = {"cuda_graph": not args.eager}
    policy = load_policy(args.export, device=args.device, overrides=overrides)
    print(f"{type(policy).__name__} on {torch.cuda.get_device_name(policy.device)}, "
          f"expert {policy.config.get('expert')}, cuda_graph={not args.eager}", flush=True)
    rng = np.random.default_rng(0)
    instruction = "open the drawer"
    for seed in range(10):                                   # warm-up (and graph capture)
        policy.predict(*frames(rng), instruction, seed)
    latency, model, encode = [], [], []
    for seed in range(args.calls):
        policy.predict(*frames(rng), instruction, 1000 + seed)
        latency.append(policy.last["latency_seconds"])
        model.append(policy.last["forward_seconds"])
        encode.append(policy.last["encode_seconds"])
    summary("predict total", latency)
    summary("  model (sampler)", model)
    summary("  encode (inputs)", encode)

    if not args.eager:                                       # graph == eager, same inputs
        eager = load_policy(args.export, device=args.device, overrides={"cuda_graph": False})
        worst = 0.0
        for seed in range(20):
            inputs = frames(np.random.default_rng(seed))
            a = policy.predict(*inputs, instruction, seed)
            b = eager.predict(*inputs, instruction, seed)
            worst = max(worst, float(np.abs(a - b).max()))
        print(f"graph vs eager: max |action diff| over 20 calls = {worst:.3g}", flush=True)
        del eager
    if args.breakdown:
        print("eager stage breakdown:")
        breakdown(policy, min(args.calls, 100))


if __name__ == "__main__":
    main()
