# Pixel Motion Diffusion is What We Need for Robot Control

[E-Ro Nguyen*](https://eronguyen.me), [Yichi Zhang*](https://scholar.google.com/citations?user=HOCyXzsAAAAJ&hl), [Kanchana Ranasinghe](https://kahnchana.github.io/), [Xiang Li](https://xxli.me/), [Michael S Ryoo](http://michaelryoo.com)

Stony Brook University

\*Equal contribution

<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Nguyen_Pixel_Motion_Diffusion_is_What_We_Need_for_Robot_Control_CVPR_2026_paper.pdf"><img src="https://img.shields.io/badge/CVPR-2026-blue?style=flat-square" alt="Paper"></a>
<a href='https://arxiv.org/abs/2509.22652'><img src='https://img.shields.io/badge/ArXiv-2509.22652-red'></a>
<a href='https://eronguyen.github.io/DAWN/'><img src='https://img.shields.io/badge/Project-Page-Blue'></a>
<a href='https://huggingface.co/nero1342/DAWN-SMILE-CALVIN'><img src='https://img.shields.io/badge/%F0%9F%A4%97-Checkpoints-yellow'></a>

<p align="center">
  <img src=".github/assets/overview.png" width="100%" alt="DAWN Overview"/>
</p>

**DAWN** is a unified diffusion-based framework for language-conditioned robotic manipulation
that bridges high-level motion intent and low-level robot action via structured pixel motion
representation.

---
## 🔥 Updates
- **[Dec 2026]** 🎉 **DAWN-SMILE**: a new action expert that predicts each action chunk as the
  control points of a cubic B-spline ([SMILE](https://arxiv.org/html/2608.29432)) instead of
  step by step, with **2 director steps at 88 ms per action chunk** on one RTX A5000
  ([results](#-results)). A VPP + SMILE version is available at
  [nero1342/VPP-SMILE](https://github.com/nero1342/VPP-SMILE).
- **[May 2026]** DAWN code & weights released.
- **[Feb 2026]** 🎉 Our paper has been accepted to **CVPR 2026**!
- **[Sep 2025]** 📄 Initial arXiv release.
---

### ⚡ Changes from the paper

This release improves on the CVPR 2026 version in both speed and accuracy, so its numbers differ
from the paper's:

- **Faster motion director:** v-prediction with zero terminal SNR samples the motion in 2 steps (25 in
  the paper), and the whole sampler runs as one CUDA graph, for about 88 ms per action chunk on
  one RTX A5000.
- **Motion read as a latent:** the action expert reads the director's motion latent directly,
  instead of DINOv3 features of the decoded flow image.

## 📷 Checkpoints

All three are DAWN exports (`model.pth` with the director and the expert, `config.json`,
`dataset_stats.json`) that `scripts/eval.sh` and `dawn.policy.load_policy` read directly. They
share the same motion director: Stable Diffusion v1.5 (timbrooks/instruct-pix2pix).

| checkpoint | action expert | datasets | default sampling |
| --- | --- | --- | --- |
| [nero1342/DAWN-SMILE-CALVIN](https://huggingface.co/nero1342/DAWN-SMILE-CALVIN) | [SMILE](https://arxiv.org/html/2608.29432) (B-spline EDP) | CALVIN ABC | 2 director + 10 expert steps |
| [nero1342/DAWN-CALVIN-EXTERNAL](https://huggingface.co/nero1342/DAWN-CALVIN-EXTERNAL) | EDP | DROID + CALVIN ABC | 2 director + 10 expert steps |
| [nero1342/DAWN-CALVIN](https://huggingface.co/nero1342/DAWN-CALVIN) | EDP | CALVIN ABC | 2 director + 10 expert steps |

```bash
hf download nero1342/DAWN-SMILE-CALVIN --local-dir outputs/dawn_smile/exports/hf
scripts/eval.sh outputs/dawn_smile/exports/hf      # results: outputs/dawn_smile/eval-hf
```

The frozen pretrained parts are not in `model.pth`; they are downloaded from the Hugging Face hub
on first use:

| part | model |
| --- | --- |
| director VAE | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |
| image encoder | [facebook/dinov3-convnext-small-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m) (gated: accept its license first) |
| text encoder | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| director UNet architecture (weights replaced by `model.pth`) | [timbrooks/instruct-pix2pix](https://huggingface.co/timbrooks/instruct-pix2pix) |

## 📊 Results

CALVIN ABC→D (trained as in the checkpoints table), 1,000 chains of 5 instructions, 2 director + 10 expert steps (the default), on RTX A5000.
The columns 1–5 give the success rate for completing at least N instructions in a row.

| checkpoint | avg len | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| DAWN-SMILE-CALVIN | 4.224 | 97.1% | 90.4% | 83.9% | 78.5% | 72.5% |
| DAWN-CALVIN-EXTERNAL | 4.110 | 96.3% | 88.7% | 82.0% | 75.3% | 68.7% |
| DAWN-CALVIN | 4.034 | 92.9% | 86.7% | 79.8% | 74.5% | 69.5% |

Latency of one policy alone on one RTX A5000 (CUDA graph, batch 1, one 10-step action chunk):

| director steps | per chunk | director | expert (10 steps) | VAE encode + DINOv3 |
| --- | --- | --- | --- | --- |
| 2 | 85–88 ms | 60 ms | 36 ms | 23 ms |
| 4 | 128 ms | 115 ms | 36 ms | 23 ms |
| 10 | 254 ms | 240 ms | 32 ms | 23 ms |

The evaluation is deterministic on a given GPU (the same chains and seeds give identical
rollouts). Across GPU types, bf16 numerics move a 1,000-chain result by about ±0.1 avg len, so
compare runs on the same machine. `python tools/bench_policy.py EXPORT --breakdown` measures the
latency.

## Overview

A **motion director** (Stable Diffusion 1.5, instruct-pix2pix layout) predicts the scene's
motion (optical flow t → t + 10, as a latent) from the observation and the instruction; an
**action expert** (EDP, or the B-spline SMILE expert) reads that motion with the observation,
the instruction and proprio, and denoises the action chunk.

```
observation ──DINO──► observation tokens
     │                       │
     ▼                       ▼
motion director: observation + text ──► motion latent
                                             ▼
action expert: [text | observation | motion | proprio] ──► action chunk
```

Architecture and code layout: [docs/architecture.md](docs/architecture.md).

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install --torch-backend=cu118 -e ".[train,test]"
scripts/install_calvin_sim.sh                 # the CALVIN simulator, for evaluation only
# the prepared CALVIN ABC→D training data (79 GB), where the configs expect it
hf download nero1342/dawn_calvin_play --repo-type dataset --local-dir data/calvin_play_v2
```

Details: [docs/installation.md](docs/installation.md). The data
([nero1342/dawn_calvin_play](https://huggingface.co/datasets/nero1342/dawn_calvin_play): CALVIN
`task_ABC_D` with official + oracle language windows and the CLIP text cache) and how to prepare
it yourself, DROID and the latent caches: [docs/dataset.md](docs/dataset.md).

## Train

```bash
# 1. motion director
scripts/train.sh outputs/director  

# 2. action expert with oracle pixel motion
scripts/train.sh outputs/expert stage=expert init_director=outputs/director/exports/step_N    

# 3. finetune action expert with predicted pixel motion (optional)
scripts/train.sh outputs/expert_ft stage=expert_ft init=outputs/director/exports/step_N init_expert=outputs/expert/exports/step_M 
```

Add `model/expert=smile` for the SMILE expert. Every checkpoint writes an export
(`OUTPUT/exports/step_N`) that the evaluation runs; re-running a command resumes. Config
groups, the released recipes and adding another architecture: [docs/training.md](docs/training.md).

## Evaluate

```bash
scripts/eval.sh EXPORT                                    # 1,000 CALVIN chains; GPUS=0,1,2,3 LANES=2
scripts/eval.sh EXPORT --director-steps 2 --num-inference-steps 10
python tools/bench_policy.py EXPORT --breakdown           # latency, one policy alone on one GPU
```

Results land in `<run>/eval-<export>` (`summary.json`: avg len, per-length and per-task
success); repeat the command to resume. Options, outputs, videos and determinism:
[docs/evaluation.md](docs/evaluation.md).

## Tests

```bash
python -m pytest tests -q     # the end-to-end training test is skipped without CUDA
```

## 📖 Citation

If you find our work useful, please consider citing:

```bibtex
@article{nguyen2025dawn,
  title   = {Pixel Motion Diffusion is What We Need for Robot Control},
  author  = {Nguyen, E-Ro and Zhang, Yichi and Ranasinghe, Kanchana and Li, Xiang and Ryoo, Michael S},
  journal = {arXiv preprint arXiv:2509.22652},
  year    = {2025}
}
```
