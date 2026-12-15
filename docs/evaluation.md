# Evaluation (CALVIN)

```bash
scripts/eval.sh outputs/smile_joint/exports/step_005000                  # GPUS=0,1,2,3 LANES=2
GPUS=0 LANES=1 scripts/eval.sh outputs/smile_joint/exports/step_005000 --num-sequences 4
RECORD=20 scripts/eval.sh outputs/smile_joint/exports/step_005000        # + videos of 20 chains
RECORD=20 scripts/eval.sh EXPORT --dense     # videos at 30 fps (every simulator step), not 3 fps
```

`scripts/eval.sh` runs `python -m evaluation.calvin run` (and `python -m
evaluation.calvin.videos` with `RECORD`) and logs to `eval.log` in the results folder.
Results land in `<run>/eval-<export>` (`-N` added for `--num-sequences N` < 1000), or
`--output`; repeat the command to resume. The process title shows the progress, the running
avg len and the ETA (`dawn-eval 468/1000 len 4.09 eta 22m <run>/<eval folder>`).

`--director-steps`, `--motion-level`, `--motion-guidance`, `--num-inference-steps`,
`--guidance` and `--replan-steps` override the export's settings, e.g.

```bash
scripts/eval.sh EXPORT --director-steps 2 --num-inference-steps 10 --output <run>/eval-ds2-is10
```

## What it writes

| file | content |
| --- | --- |
| `contract.json` | the settings the run used (export config + overrides) |
| `receipts/` | one JSON per finished chain: its tasks, completed count, steps per subtask, what the oracle saw on failure, latencies |
| `summary.json` | `avg_len`, `chain_success` (completing at least 1..5 in a row), per-task success and failures, latency and timing breakdown |
| `videos/` | with `RECORD`: `chain_<id>_<completed>.mp4`, linked by task and by length |
| `logs/` | one log per lane (policy + simulator) |

## Lanes and the simulator

Each lane is one policy process plus one simulator process; `GPUS` × `LANES` lanes run
together. The simulator runs in its own environment: `scripts/install_calvin_sim.sh` builds it
once (`.venv-sim` and a CALVIN checkout in `third_party/`, see `docs/installation.md`), and its
config is in `evaluation/calvin/sim_config/`. On a 24 GB GPU (RTX A5000) 4 lanes fit; with 5,
some lanes run out of memory (EGL or cuBLAS allocation errors, or the sampler's CUDA graph
falling back to eager).

## Determinism

Seeds come from the chain, subtask and step, so a rerun on the same GPU with the same lanes
gives identical rollouts. Across GPU types bf16 numerics change trajectories: on 50 chains,
3/50 were identical between two GPU types and 45/50 had the same completed count. A 1,000-chain
avg len moves by about ±0.1, so compare runs on the same machine.

## Latency

```bash
python tools/bench_policy.py EXPORT --breakdown     # one policy alone on one GPU, no simulator
```

It times `predict` on synthetic frames (CUDA graph unless `--eager`), checks the graph against
eager, and with `--breakdown` times DINO, VAE encode, the director, the expert's encoder and the
action steps. The eval's own latency (`summary.json`) is higher, as lanes share the GPU.
