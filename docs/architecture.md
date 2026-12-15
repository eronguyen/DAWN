# Architecture and code layout

Motion first, then action, on CALVIN: a **motion director** (Stable Diffusion 1.5,
instruct-pix2pix layout) predicts the motion of the scene as an image (the optical flow between
frame t and t + k, coded in HSV), and an **action expert** (EnhancedDiffusionPolicy, EDP: an EDM
diffusion policy) reads that motion, the observation, the instruction and proprio, and denoises
the action chunk.

```
observation ──DINO──► observation tokens
     │                       │
     ▼                       ▼
motion director: observation + text ──► motion latent
                                             ▼
action expert: [text | observation | motion | proprio] ──► action chunk
```

The two modules meet only through the motion, so they train separately.

## Layout

```
dawn/
  models/
    motion_director/
      sd15.py          SD15Director: instruct-pix2pix UNet (8-ch conv_in) over the observation
                       latent, CLIP text + DINO tokens; v-prediction with zero terminal SNR,
                       DDIM sampler with CFG
    action_expert/
      edp.py           EnhancedDiffusionPolicy: encoder over [text | observation | motion |
                       proprio] tokens, AdaLN decoder over the chunk; EDM loss, DPM-Solver-1;
                       motion inputs (dino | latent | observation), motion levels and sources
      smile.py         SmileCodec (chunk <-> B-spline coefficients) and
                       SmileActionExpert(EnhancedDiffusionPolicy): overrides `loss` (encode)
                       and `sample` (decode)
    arch/
      dawn.py          Dawn: director -> motion -> action expert; `sample` (inference),
                       the two training losses, validation sampling, exports
    pixel_motion/      the motion itself: optical flow t -> t + k as an HSV image
      estimator.py     PixelMotionEstimator (RAFT) and the training target
      utils.py         flow <-> HSV image, flow metrics, arrows
    encoder/           the frozen encoders of the inputs
      dino.py          DinoEncoder: DINOv3 tokens of the observation
      clip.py          ClipEncoder: CLIP text states and their cache (text_cache_clip)
    common/images.py   fitting observations to the model's input size
  data/
    episode.py         EpisodeDataset, the base: every frame of an episode once, one of its
                       instructions, the latent cache; JointDataset (folders trained together)
    common/            what every dataset, converter and the policy share:
      layout.py        the observation: main | wrist side by side (pair, default) or stacked
      sample.py        normalization, action chunk, augmentation, the observation image
      packed.py        reader of the packed (JPEG / PNG blobs + offsets, memory-mapped) sessions
    builder.py         build_datasets: the `data` group's `_target_` (train, validation, stats)
    calvin/            prepare.py (official release -> data folder, + annotations.yaml);
                       oracle.py (the task oracle's labels, P1: states, label, events);
                       frame.py: CalvinFrameDataset(EpisodeDataset), labelled windows inside
                       long play sessions (official + oracle), the sampling plans
    droid/             prepare.py (RLDS shards -> data folder, read with EpisodeDataset)
  config.py            the run config (Hydra composition, a saved run's config)
  trainer.py           generic training loop: accelerate DDP, EMA, checkpoints, resume;
                       validation and export are the model's (`evaluate`, `export`)
  validation.py        validation during training (losses, action error, flow metrics, panels)
  policy.py            an export -> actions: DawnPolicy (CUDA-graph sampler), load_policy
  scripts/             caches computed by models over a data folder: encode_text (CLIP),
                       encode_latents (VAE + RAFT)
train.py               generic entry point: config -> accelerator -> instantiate(data),
                       instantiate(model) -> Trainer
configs/               Hydra config groups, one folder per module (see docs/training.md)
  config.yaml          the defaults list: as it stands, stage 1 (the director)
  stage/               director | expert | expert_ft
  model/               dawn.yaml, and its parts (chosen as model/<group>=<option>):
    director/          sd15
    expert/            edp | smile
    motion_input/      dino | latent
  data/                calvin_play | calvin_droid
  wandb/               (the train and val settings are sections of config.yaml)
evaluation/calvin/     the 1000-chain CALVIN rollout evaluation (policy lanes + simulator)
scripts/               train.sh (multi-GPU launcher, tee's OUTPUT/train.log), train_stage2.sh (the stage-2
                       expert recipe: ABC, all proprio, desk recolour, compiled), train_stage3.sh,
                       eval.sh (CALVIN evaluation),
                       install_calvin_sim.sh + sim_python.sh (the simulator's environment)
tools/                 expand_obs_expert, combine_export, val_export, bench_policy, profile_step
tests/
```

## Exports

An export is a folder with `model.pth` (director and expert state dicts), `config.json` (the
inference contract: sampler settings, and the director's and the expert's `_target_` +
options) and `dataset_stats.json`. Training writes one per checkpoint
(`OUTPUT/exports/step_N`), the evaluation and `dawn.policy.load_policy` read them, and the
released checkpoints are exports.
