"""The run config (Hydra groups, a saved run's config), the export contract, and an end-to-end run
of `python train.py` on a tiny SD1.5 / DINO (train, validate, export, resume, the next
stage from the export, the policy)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from dawn.config import load_config
from dawn.models.arch.dawn import EXPORT, export_config, observation_size

ROOT = Path(__file__).resolve().parents[1]


def test_groups_compose(tmp_path):
    base = load_config([str(tmp_path / "base")])
    assert base.model.train == "director" and base.model.director.path == "timbrooks/instruct-pix2pix"
    assert base.model.director._target_.endswith("sd15.SD15Director.from_pretrained")
    assert base.model.expert._target_.endswith("edp.EnhancedDiffusionPolicy")
    assert base.model.expert.motion_input == "dino" and base.model.director_steps == 10
    assert "smile" not in base.model.expert and "colour_jitter" not in base.data
    assert base.train.batch_size == 16 and base.train.ema_decay == 0.9999
    latent = load_config([str(tmp_path / "l"), "stage=expert"])          # stage 2: motion dropout
    assert latent.model.train == "expert" and latent.model.expert.motion_input == "latent"
    assert latent.model.expert.motion_levels and not latent.model.expert.motion_sources
    assert latent.model.expert.level_null == 0.15 and latent.model.expert.level_clean == 0.85
    assert latent.train.batch_size == 32 and latent.model.director_steps == 10
    other = load_config([str(tmp_path / "o"), "data=calvin_droid", "+data.colour_jitter.hue=[0,0]",
                         "stage=expert_ft", "model.expert.motion_input=observation"])
    assert other.data.root == "data/calvin_play_v2" and len(other.data.extra) == 1
    assert other.data.extra[0].root == "data/droid_play_v2"
    assert other.data.extra[0].dataset._target_ == "dawn.data.episode.EpisodeDataset"
    assert other.data.dataset._target_.endswith("calvin.frame.CalvinFrameDataset")
    assert other.data.colour_jitter.hue == [0.0, 0.0] and other.model.motion == "estimated"
    assert other.model.expert.motion_input == "observation"              # the command line wins
    with pytest.raises(Exception):
        load_config([str(tmp_path / "j"), "stage=expert_joint"])           # now stage=expert_ft
    with pytest.raises(Exception):
        load_config([str(tmp_path / "a"), "augment=mild"])                 # no augment group
    for moved in ("action_expert=smile", "motion_input=latent", "motion_director=sd15"):
        with pytest.raises(Exception):                                    # now model/<group>
            load_config([str(tmp_path / "m"), moved])
    with pytest.raises(Exception):
        load_config([str(tmp_path / "w"), "data=calvin_windows"])      # one data format: play
    with pytest.raises(FileNotFoundError, match="config groups"):
        load_config([str(tmp_path / "x"), "expert.yaml"])
    cfg = load_config([str(tmp_path / "run"), "stage=expert_ft", "model/expert=smile",
                       "train.batch_size=8", "init=some/export"])
    assert cfg.model.train == "expert" and cfg.model.motion == "estimated"
    assert cfg.model.director_steps == 4 and cfg.train.ema_decay == 0.999
    expert = cfg.model.expert
    assert expert.motion_input == "latent" and expert.motion_levels and expert.motion_sources
    assert expert._target_.endswith("SmileActionExpert") and expert.smile.k == 8
    assert (expert.level_null, expert.level_clean, expert.predicted_frac) == (0.15, 0.35, 0.4)
    for removed in ("latent_levels", "latent_levels_sources", "observation"):
        with pytest.raises(Exception):                                    # one latent config
            load_config([str(tmp_path / "r"), f"model/motion_input={removed}"])
    assert cfg.model.image_size == 256 and cfg.model.layout == "pair" and "mode" not in cfg.data
    assert cfg.model._target_.endswith("Dawn.from_pretrained") and cfg.model.action_horizon == 10
    assert cfg.data._target_.endswith("build_datasets") and cfg.data.val_every == 1000
    assert cfg.train.batch_size == 8 and cfg.init == "some/export"
    assert cfg.wandb.name == "run" and cfg.wandb.enabled
    probe = load_config([str(tmp_path / "p"), "probe=3"])
    assert probe.model.train == "director" and probe.train.max_steps == 3
    assert probe.train.save_every == 0 and not probe.wandb.enabled
    assert probe.data.val_every == 0
    stack = load_config([str(tmp_path / "s"), "data.layout=stack"])
    assert export_config(stack)["image_size"] == 256 and export_config(stack)["layout"] == "stack"
    assert observation_size(stack.model.image_size, stack.model.layout) == (512, 256)
    assert "canvas" not in stack.model and "canvas" not in stack.data
    assert "proprio_dim" not in str(export_config(stack).keys() - EXPORT.keys())
    assert list(stack.model.proprio) == list(range(15))               # the default: all 15
    assert stack.data.dataset.desk_recolour == 0.5                    # the default desk recolour
    stored = load_config([str(tmp_path / "e"), "data.proprio=null"])  # the folder's 8 columns
    assert stored.model.proprio is None
    contract = export_config(stack)
    assert contract["proprio_dim"] == 15 and contract["proprio_indices"] == list(range(15))


def test_export_contract(tmp_path):
    cfg = load_config([str(tmp_path / "run"), "stage=expert", "model/expert=smile"])
    contract = export_config(cfg)
    assert set(EXPORT) <= set(contract)
    assert contract["layout"] == "pair" and "canvas" not in contract
    assert contract["image_size"] == 256 and contract["flow_k"] == 10
    expert = contract["expert"]
    assert contract["format"] == "dawn_state_dict" and "arch" not in contract
    assert contract["director"] == {"_target_": cfg.model.director._target_,
                                    "path": "timbrooks/instruct-pix2pix", "vae": "sdxl", "objective": "v_zsnr"}
    assert expert["_target_"].endswith("smile.SmileActionExpert") and expert["smile"] == {
        "k": 8, "degree": 3, "rot_mode": "flat", "stats_mode": "running", "running_momentum": 0.01}
    assert expert["dim"] == 768 and expert["motion_input"] == "latent" and expert["level_null"] == 0.15
    # every key is an argument of the expert
    import inspect

    from dawn.models.action_expert.edp import EnhancedDiffusionPolicy

    assert set(expert) - {"_target_", "smile"} <= set(
        inspect.signature(EnhancedDiffusionPolicy.__init__).parameters)
    json.dumps(contract)


def test_a_saved_run_config_loads(tmp_path):
    # a saved run config reproduces the run; key=value overrides still win over it
    saved = tmp_path / "saved.yaml"
    run = load_config([str(tmp_path / "a"), "stage=expert_ft", "model/expert=smile", "train.lr=3e-5"])
    OmegaConf.save(run, saved)
    again = load_config([str(tmp_path / "a"), str(saved)])
    assert again == run
    assert load_config([str(tmp_path / "a"), str(saved), "train.lr=1e-6"]).train.lr == 1e-6
    for group in ("stage=expert", "model/expert=edp"):          # would be silently ignored
        with pytest.raises(ValueError, match="group option"):
            load_config([str(tmp_path / "a"), str(saved), group])


def test_latent_cache_is_root_only(tmp_path):
    from dawn.data.builder import build_datasets
    with pytest.raises(ValueError, match="latent_cache"):
        build_datasets(root=tmp_path, extra=[str(tmp_path)], latent_cache=tmp_path)


# ----------------------------------------------------------------------------- end to end
def tiny_pretrained(root):
    """An SD1.5-shaped folder (unet/, vae/) and a DINOv3 ConvNeXt folder, both tiny."""
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

    torch.manual_seed(0)
    UNet2DConditionModel(
        sample_size=32, in_channels=8, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=768,
        attention_head_dim=8, norm_num_groups=8).save_pretrained(root / "sd15" / "unet")
    AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1,
                  block_out_channels=(8, 8, 8, 8), norm_num_groups=4,
                  down_block_types=("DownEncoderBlock2D",) * 4,
                  up_block_types=("UpDecoderBlock2D",) * 4).save_pretrained(root / "sd15" / "vae")
    DINOv3ConvNextModel(DINOv3ConvNextConfig(hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1])
                        ).save_pretrained(root / "dino")


def play_data(root):
    """A play folder (training + validation) made by dawn.data.calvin.prepare from a tiny raw release,
    with a stand-in text cache."""
    from fake_calvin import write_raw
    from fake_text import write_cache
    from dawn.scripts.encode_text import collect_instructions
    from dawn.data.calvin.prepare import build

    for split, seed in (("training", 0), ("validation", 1)):
        write_raw(root / "raw" / split, [(0, 19), (20, 39)],
                  [(0, 11, "open_drawer", "w0"), (20, 31, "open_drawer", "w1"), (26, 37, "turn_on_led", "w2")],
                  seed=seed)
    play = root / "play"
    build(root / "raw" / "training", None, play, workers=1)
    build(root / "raw" / "validation", None, play / "validation", workers=1)
    write_cache(play / "text_cache_clip", collect_instructions(play))
    return play


def test_train_export_resume_and_the_next_stage(gpu, tmp_path):
    tiny_pretrained(tmp_path)
    play = play_data(tmp_path / "calvin")
    common = [f"model.director.path={tmp_path / 'sd15'}", "model.director.vae=sd15", f"model.dino={tmp_path / 'dino'}",
              f"data.root={play}", "wandb.enabled=false",
              "train.batch_size=2", "train.workers=0", "train.warmup=1", "train.save_every=2",
              "train.ema_decay=0.9", "train.ema_device=cpu", "val.every=2", "val.samples=2",
              "val.metric_samples=0", "val.batch_size=2", "val.num_inference_steps=2",
              "model.director_steps=2", "model.expert.dim=32", "model.expert.heads=4",
              "model.expert.encoder_layers=1", "model.expert.decoder_layers=1",
              "model.expert.motion_input=latent",    # the director's export holds an expert too
              "train.log_every=1"]
    environment = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=str(gpu.index or 0))

    def run(output, steps, *arguments):
        result = subprocess.run([sys.executable, str(ROOT / "train.py"), str(output), *arguments, *common,
                                 f"train.max_steps={steps}"], env=environment, cwd=ROOT,
                                capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
        return result.stdout + result.stderr

    # stage 1: the director; a second call resumes
    director = tmp_path / "director"
    log = run(director, 2)
    assert "[val] step=2" in log and "flow_epe=" in log and (director / "TRAINING_DONE").exists()
    train = [line for line in log.splitlines() if "[train]" in line]      # log_every=1 below
    assert train and all(" mem=" in line and "loss=" in line for line in train)
    assert "PEAK_MEMORY" in log and "allocated=0.0GiB" not in log
    export = director / "exports" / "step_000002"
    contract = json.loads((export / "config.json").read_text())
    assert contract["layout"] == "pair" and contract["image_size"] == 256
    state = torch.load(export / "model.pth", weights_only=True)
    assert set(state) == {"director", "expert"}
    assert all(v.dtype == torch.bfloat16 for g in state.values() for v in g.values())
    assert not any(k.startswith("vae.") for k in state["director"])
    log = run(director, 4)
    assert "resumed from" in log and "step 2" in log
    assert sorted(p.name for p in (director / "checkpoints" / "state").iterdir()) == ["step_000004"]
    assert sorted(p.name for p in (director / "checkpoints" / "weights").iterdir()) == \
        ["ema_step_000004.pt", "step_000004.pt"]
    # a checkpoint holds what the run trains (fp32), not the frozen modules
    saved = torch.load(director / "checkpoints" / "weights" / "step_000004.pt", weights_only=True)
    assert set(saved) == {"director", "step"} and not any(k.startswith("vae.") for k in saved["director"])
    assert all(v.dtype == torch.float32 for v in saved["director"].values())
    assert not (director / "checkpoints" / "state" / "step_000004" / "model.safetensors").exists()
    # the expert (joint recipe + SMILE, latents and the director computed online) from its export
    expert = tmp_path / "expert"
    log = run(expert, 2, "stage=expert_ft", "model/expert=smile",
              f"init_director={director / 'exports' / 'step_000004'}", "val.at_start=true",
              "data.proprio=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]",
              "model.expert.objective=flow",
              "model.expert.predicted_frac=0.5")
    assert "director initialized from" in log and "[val] step=0" in log
    assert "action_l1_none=" in log and "action_l1_pred=" in log
    export = expert / "exports" / "step_000002"
    state = torch.load(export / "model.pth", weights_only=True)
    assert state["expert"]["smile.mean"].dtype == torch.float32
    before = torch.load(director / "exports" / "step_000004" / "model.pth", weights_only=True)
    assert all(torch.equal(v, before["director"][k]) for k, v in state["director"].items())
    # resumed: the expert from its checkpoint, the frozen director from init_director again
    saved = torch.load(expert / "checkpoints" / "weights" / "step_000002.pt", weights_only=True)
    assert set(saved) == {"expert", "step"} and "smile.mean" in saved["expert"]
    log = run(expert, 3, "stage=expert_ft", "model/expert=smile",
              f"init_director={director / 'exports' / 'step_000004'}",
              "data.proprio=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]",
              "model.expert.objective=flow", "model.expert.predicted_frac=0.5")
    assert "resumed from" in log and "director initialized from" in log
    export = expert / "exports" / "step_000003"
    state = torch.load(export / "model.pth", weights_only=True)
    assert all(torch.equal(v, before["director"][k]) for k, v in state["director"].items())
    # the policy of that export, eager and as a CUDA graph
    from dawn.policy import load_policy

    rng = np.random.default_rng(0)
    frames = (rng.integers(0, 256, (200, 200, 3), dtype=np.uint8),
              rng.integers(0, 256, (84, 84, 3), dtype=np.uint8), rng.standard_normal(15) * 0.1)
    actions = []
    for graph in (False, True):
        policy = load_policy(export, device=gpu, overrides={
            "cuda_graph": graph, "text_encoder": "openai/clip-vit-large-patch14"})
        actions.append(policy.predict(*frames, "open it", seed=3, visualize=not graph))
        assert actions[-1].shape == (10, 7) and set(np.unique(actions[-1][:, -1])) <= {-1.0, 1.0}
    assert policy.sampler_graph is not None and np.abs(actions[0] - actions[1]).max() < 0.05
    assert policy.config["proprio_dim"] == 15 and "angles" in policy.stats      # all 15 columns
    assert policy.config["expert"]["objective"] == "flow"


def test_ema_warmup():
    """The EMA's decay ramps (1 + n) / (10 + n) up to train.ema_decay: early exports are not
    the initial weights."""
    from dawn.trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.ema_decay = 0.9999
    decays = [trainer.ema_decay_at(n) for n in (0, 90, 990, 10 ** 6)]
    assert decays[0] == 0.1 and abs(decays[1] - 0.91) < 1e-9 and abs(decays[2] - 0.991) < 1e-9
    assert decays[3] == 0.9999
    # what is left of the initial weights after 2,500 updates
    left = 1.0
    for n in range(2500):
        left *= trainer.ema_decay_at(n)
    assert left < 0.01
