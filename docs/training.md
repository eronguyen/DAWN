# Training

`scripts/train.sh OUTPUT [group=option ...] [key=value ...]`: the config is composed by
[Hydra](https://hydra.cc) from the groups in `configs` (`config.yaml` holds the defaults
list); `group=option` picks a file of a group, `key=value` overrides one key. The motion
director and the action expert are named by `_target_` in their group's files and built with
`hydra.utils.instantiate`, so a new one is a class plus a yaml file.

Re-running a command resumes from `OUTPUT/checkpoints`. Only the latest checkpoint is kept; it
holds the weights the run trains, their EMA and the optimizer, in fp32. The frozen modules come
back from the pretrained weights and `init*`, so keep those exports until the run is done.
Every checkpoint also writes `OUTPUT/exports/step_N/{model.pth, config.json,
dataset_stats.json}`, the policy the evaluation runs (EMA weights if `train.ema_decay > 0`). A
stage starts from earlier exports with `init=` (director and expert), `init_director=` and
`init_expert=` (one module of another export).

## The three stages

```bash
# 1. the motion director (the defaults)
scripts/train.sh outputs/director
# 2. the action expert on the RAFT motion latent (computed online; data.latent_cache=<cache> reads
#    precomputed latents, docs/dataset.md), motion dropout: 15% no motion
scripts/train.sh outputs/expert stage=expert init_director=outputs/director/exports/step_N
# 3. the joint expert: no motion, clean RAFT motion, and the director's motion (online) (optional)
scripts/train.sh outputs/expert_ft stage=expert_ft init=outputs/director/exports/step_N init_expert=outputs/expert/exports/step_M train.max_steps=10000
```
or, for stages 2 and 3, the scripts with the released experts' recipe (4 GPUs × 64, compiled;
`EXPERT=smile` for SMILE; their headers list the options):

```bash
DIRECTOR=outputs/director/exports/step_N scripts/train_stage2.sh    # -> outputs/expert_edp
scripts/train_stage3.sh       # from outputs/expert_edp/exports/step_010000 -> outputs/expert_ft_edp
```

## Config groups

| group | options |
| --- | --- |
| `stage` | `director` (default): stage 1. `expert`: stage 2, the expert on the RAFT motion latent with motion dropout (15% no motion, 85% clean). `expert_ft`: stage 3, the joint expert: 15% no motion, 35% clean RAFT motion, 40% the frozen director's motion sampled online, tagged by source, 10% RAFT motion partly noised (4 director steps, EMA 0.999). The shares are `model.expert.level_null`, `level_clean`, `predicted_frac` |
| `model/director` | `sd15`: `SD15Director` |
| `model/expert` | `edp` (default): `EnhancedDiffusionPolicy`. `smile`: `SmileActionExpert`, B-spline coefficients instead of steps. `model.expert.objective=edm\|flow` picks the expert's diffusion objective |
| `model/motion_input` | `dino` (default): DINO tokens of the motion image. `latent`: `[observation latent \| motion latent]` with motion levels and, when `motion_sources`, the director's motion online; one draw per sample of no motion / clean / predicted / partly noised (`configs/model/motion_input/latent.yaml`). `model.expert.motion_input=observation`: the ablation without motion |
| `data` | `calvin_play` (default), `calvin_droid` (joint: CALVIN + DROID, `data.extra`) |

## The SMILE recipe (DAWN-SMILE-CALVIN)

```bash
scripts/train.sh outputs/smile_joint stage=expert_ft init_director=outputs/director/exports/<step_N> model/expert=smile train.batch_size=128 train.max_steps=15000
```
