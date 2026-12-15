# Installation (uv)

DAWN needs Python 3.10 – 3.12 (developed on 3.11), an NVIDIA GPU, and
[uv](https://docs.astral.sh/uv/) 0.8 or newer (for `--torch-backend`).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # if uv is not installed
```

## 1. The training / policy environment

```bash
cd DAWN
uv venv --python 3.11                                 # creates .venv
source .venv/bin/activate
uv pip install --torch-backend=cu118 -e ".[train,test]"
```

`--torch-backend` picks the PyTorch wheels (`torch==2.7.1`, `torchvision==0.22.1`, pinned in
`pyproject.toml`) for your CUDA:

| GPUs | backend |
| --- | --- |
| RTX A5000 / RTX 6000 Ada and other pre-Blackwell cards | `cu118` (what the code is tested on) |
| RTX PRO 6000 Blackwell / RTX 50xx | `cu128` (cu118 has no kernels for them) |
| let uv look at the driver | `auto` |

The extras: `train` adds wandb, `test` adds pytest. Without activating the environment,
prefix commands with `uv run` or use `.venv/bin/python`.

On Blackwell with the `cu128` wheels, the NCCL that torch 2.7.1 pins (2.26.2) crashed on
multi-GPU runs on our machine ("illegal memory access" at the first broadcast); a newer one
fixes it:

```bash
uv pip install "nvidia-nccl-cu12==2.32.7"
```

Re-running the `uv pip install ... -e ".[train,test]"` line puts NCCL 2.26.2 back; run this
one again after it.

(uv will warn that torch asks for 2.26.2; that is expected.)

## 2. Check

```bash
python -c "import torch, dawn; print(torch.__version__, torch.cuda.is_available())"
python -m pytest tests -q
```

The tests use tiny models. The end-to-end training test needs a GPU (skipped without one)
and CLIP ViT-L/14 from the Hugging Face hub or its cache.

## 3. Pretrained models

Downloaded from the Hugging Face hub on first use (set `HF_HOME` to choose where):

| model | used for | config key |
| --- | --- | --- |
| `timbrooks/instruct-pix2pix` | the motion director's UNet | `model.director.path` |
| `madebyollin/sdxl-vae-fp16-fix` | the VAE | `model.director.vae: sdxl` |
| `facebook/dinov3-convnext-small-pretrain-lvd1689m` | observation tokens | `model.dino` |
| `openai/clip-vit-large-patch14` | text | `model.clip` |

DINOv3 is a gated repository: accept its license on the hub, then `hf auth login` (or set
`HF_TOKEN`). RAFT (the flow estimator, `raft_large`) comes from torchvision into
`~/.cache/torch/hub/checkpoints`. On a machine without internet, copy both caches and set
`HF_HUB_OFFLINE=1`.

## 4. Data and outputs

The code looks for the data folders in `data/` and writes to `outputs/`, both in the
repository (and both ignored by git). Prepare the data there, or link each folder in:

```bash
mkdir -p data outputs
ln -s /path/to/calvin_play_v2 data/         # likewise droid_play_v2 (docs/dataset.md)
```

## 5. The CALVIN simulator (evaluation only)

`python -m evaluation.calvin run` runs the policy in the environment above and the CALVIN
simulator in a second Python environment, one process per lane. The simulator's packages
(`calvin_env`, pybullet, numpy 1.23, hydra 1.1) conflict with the training environment, which
is why the two are separate. One script builds it with uv:

```bash
scripts/install_calvin_sim.sh
```

It

1. clones [CALVIN](https://github.com/mees/calvin) at a pinned commit, with its
   `calvin_env` and `tacto` submodules, into `third_party/calvin` (150 MB);
2. creates `.venv-sim` (Python 3.9) and installs the pinned simulator packages and
   `calvin_env` into it;
3. imports `calvin_env` as a check and prints `CALVIN simulator environment ready`.

Nothing else is needed: the evaluation starts the simulator with `scripts/sim_python.sh`
(the default of `--sim-python`, which runs `.venv-sim/bin/python`), and the simulator's
environment description (CALVIN's `merged_config.yaml`: scene D, robot, cameras) is in the
repository, `evaluation/calvin/sim_config/` (the default of `--sim-config`). Rendering uses
EGL on the lane's GPU, so the machine needs the NVIDIA driver's EGL library (no display).

```bash
python -m evaluation.calvin run --checkpoint outputs/<run>/exports/step_N --gpus 0 \
    --num-sequences 4 --record 1          # a 4-chain smoke test; 1000 chains by default
```

Other locations: `CALVIN_ROOT=... SIM_VENV=... scripts/install_calvin_sim.sh`. To use an
existing environment instead, set `SIM_PYTHON=/path/to/python` (and `CALVIN_ROOT=/path/to/calvin`
if `calvin_env` is not installed in it but checked out there), or pass `--sim-python`.

## Launching

`scripts/train.sh` uses `python` from the active environment; `PY=.venv/bin/python
scripts/train.sh ...` selects one explicitly.
