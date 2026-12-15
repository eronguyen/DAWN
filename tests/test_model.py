"""The motion director, the action expert (EDP), and the training model: its two objectives,
motion inputs, levels and sources, validation sampling and exports. Tiny UNet / VAE and a fake
DINO encoder, on the CPU."""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dawn.models.arch.dawn import Dawn
from dawn.models.action_expert.edp import EnhancedDiffusionPolicy
from dawn.models.action_expert.smile import SmileActionExpert
from dawn.models.motion_director.sd15 import SD15Director, widen_conv_in

TEXT_WIDTH, TOKENS, TOKEN_DIM, SIZE = 32, 5, 16, 64


def tiny_unet(in_channels=4):
    from diffusers import UNet2DConditionModel

    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=SIZE // 8, in_channels=in_channels, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=TEXT_WIDTH,
        attention_head_dim=8, norm_num_groups=8)


def tiny_vae():
    from diffusers import AutoencoderKL

    torch.manual_seed(1)
    return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1,
                         block_out_channels=(8, 8, 8, 8), norm_num_groups=4,
                         down_block_types=("DownEncoderBlock2D",) * 4,
                         up_block_types=("UpDecoderBlock2D",) * 4)


class FakeDino(nn.Module):
    """Frozen stand-in for DinoEncoder: a pooled token + a 2 x 2 grid of width 16."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, TOKEN_DIM, 8, 8)
        self.dim, self.num_tokens = TOKEN_DIM, TOKENS
        self.requires_grad_(False)

    def forward(self, images):
        grid = self.conv(F.interpolate(images.float(), size=(16, 16))).flatten(2).transpose(1, 2)
        return torch.cat([grid.mean(1, keepdim=True), grid], dim=1)


def tiny_expert(motion_input="dino", latent_grid=(SIZE // 8, SIZE // 8), **options):
    torch.manual_seed(2)
    kind = {"steps": EnhancedDiffusionPolicy, "smile": SmileActionExpert}[options.pop("action_space", "steps")]
    if kind is EnhancedDiffusionPolicy:
        options.pop("smile", None)
    return kind(
        7, 10, 8, text_dim=TEXT_WIDTH, token_dim=TOKEN_DIM, num_image_tokens=TOKENS, dim=32,
        heads=4, encoder_layers=2, decoder_layers=2, motion_input=motion_input,
        latent_grid=latent_grid, latent_channels=4 if motion_input == "observation" else 8,
        **options)


def tiny_model(image_size=SIZE, motion_input="dino", expert_options=None, **settings):
    director = SD15Director(tiny_unet(), tiny_vae(), image_token_dim=TOKEN_DIM,
                            gradient_checkpointing=False)
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    expert = tiny_expert(motion_input, (height // 8, width // 8), **(expert_options or {}))
    return Dawn(director, expert, FakeDino(), image_size=image_size, device="cpu", **settings)


def batch(size=2, seed=3, width=SIZE, height=SIZE):
    generator = torch.Generator().manual_seed(seed)
    pad = torch.zeros(size, 10, dtype=torch.bool)
    pad[0, 7:] = True
    return {"video": torch.rand(size, 3, 1, height, width, generator=generator) * 2 - 1,
            "target_image": torch.rand(size, 3, height, width, generator=generator) * 2 - 1,
            "text_hidden_states": torch.randn(size, 7, TEXT_WIDTH, generator=generator),
            "proprio": torch.randn(size, 8, generator=generator),
            "action": torch.rand(size, 10, 7, generator=generator) * 2 - 1,
            "action_is_pad": pad}


# --------------------------------------------------------------------------- director
def test_widened_unet_starts_as_pretrained():
    plain, wide = tiny_unet(), tiny_unet()
    widen_conv_in(wide)
    assert wide.conv_in.in_channels == 8 and wide.config.in_channels == 8
    x, extra = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    tokens = torch.randn(1, 3, TEXT_WIDTH)
    with torch.no_grad():
        expected = plain(x, 10, encoder_hidden_states=tokens).sample
        actual = wide(torch.cat([x, extra], 1), 10, encoder_hidden_states=tokens).sample
    assert torch.allclose(actual, expected, atol=1e-5)


def test_director_loss_and_deterministic_sampler():
    director = SD15Director(tiny_unet(), tiny_vae(), image_token_dim=TOKEN_DIM,
                            gradient_checkpointing=False, cfg_dropout=0.5)
    x = batch()
    tokens = FakeDino()(x["video"][:, :, 0])
    loss = director.loss(x["target_image"], x["video"][:, :, 0], x["text_hidden_states"], tokens)
    loss.backward()
    assert torch.isfinite(loss)
    assert director.unet.conv_in.weight.grad is not None and director.image_proj.weight.grad is not None
    assert all(p.grad is None for p in director.vae.parameters())
    noise = torch.randn(2, 4, SIZE // 8, SIZE // 8)
    first = director.sample(x["video"][:, :, 0], x["text_hidden_states"], tokens, noise, steps=3)
    again = director.sample(x["video"][:, :, 0], x["text_hidden_states"], tokens, noise, steps=3)
    guided = director.sample(x["video"][:, :, 0], x["text_hidden_states"], tokens, noise, steps=3,
                             guidance=2.0)
    assert first.shape == (2, 3, SIZE, SIZE) and first.abs().max() <= 1
    assert torch.equal(first, again) and not torch.equal(first, guided)


# --------------------------------------------------------------------------- expert
def test_expert_denoiser_is_identity_at_zero_noise():
    expert = tiny_expert().eval()
    context = torch.randn(2, 20, 32)
    x = torch.randn(2, 10, 7)
    assert torch.allclose(expert.denoise(context, x, torch.full((2,), 1e-6)), x, atol=1e-5)


def test_expert_sampler_is_dpm_solver_1():
    """The prototype's update: x <- (sigma_next / sigma) x - expm1(-h) D(x; sigma)."""
    expert = tiny_expert().eval()
    context, noise = torch.randn(2, 20, 32), torch.randn(2, 10, 7)
    sigmas = expert.sigmas(4, "cpu")
    assert torch.allclose(sigmas[:-1], torch.logspace(math.log10(80), math.log10(1e-3), 4), rtol=1e-5)
    x = noise * expert.sigma_max
    for now, later in zip(sigmas[:-1], sigmas[1:]):
        denoised = expert.denoise(context, x, now.expand(2))
        h = torch.log(now / later) if later > 0 else torch.tensor(math.inf)
        x = (later / now) * x - torch.expm1(-h) * denoised
    assert torch.allclose(expert.sample(context, noise, steps=4), x, atol=1e-5)


def test_expert_loss_ignores_padded_steps():
    expert = tiny_expert().eval()
    context = torch.randn(2, 20, 32)
    action = torch.rand(2, 10, 7)
    pad = torch.zeros(2, 10, dtype=torch.bool)
    pad[:, 6:] = True
    changed = action.clone()
    changed[:, 6:] = 50.0
    torch.manual_seed(0)
    first = expert.loss(context, action, pad)
    torch.manual_seed(0)
    assert torch.allclose(expert.loss(context, changed, pad), first)


def test_training_sigmas_are_truncated_log_logistic():
    sigma = tiny_expert().sample_sigma(20000, "cpu")
    assert sigma.min() >= 1e-3 and sigma.max() <= 80
    assert abs(float(sigma.log().median()) - math.log(0.5)) < 0.05


# --------------------------------------------------------------------------- training model
@pytest.mark.parametrize("train,motion", [("director", "estimated"), ("expert", "estimated"),
                                          ("expert", "predicted")])
def test_training_loss_trains_one_module(train, motion):
    model = tiny_model(train=train, motion=motion, director_steps=2)
    parameters = model.trainable_parameters()
    trained = model.trained_modules()
    assert {id(p) for p in parameters} == {id(p) for m in trained for p in m.parameters()}
    loss, logs = model.training_loss(batch())
    loss.backward()
    assert torch.isfinite(loss)
    assert list(logs) == (["loss_motion"] if train == "director" else ["loss_action"])
    with_grad = {id(p) for p in model.parameters() if p.grad is not None}
    assert with_grad and with_grad <= {id(p) for p in parameters}


def test_export_round_trip_and_ema_names():
    model = tiny_model(train="expert")
    model.trainable_parameters()
    state = model.policy_state()
    assert set(state) == {"director", "expert"}
    assert not any(k.startswith("vae.") for k in state["director"])
    ema = {f"expert.{k}": torch.zeros_like(v) for k, v in model.expert.state_dict().items()}
    assert all((v == 0).all() for v in model.policy_state(ema)["expert"].values())
    with pytest.raises(ValueError):
        model.policy_state({"net.expert.nope": torch.zeros(1)})
    fresh = tiny_model()
    for p in fresh.expert.parameters():
        nn.init.zeros_(p)
    fresh.load_export(state)
    for a, b in zip(fresh.expert.state_dict().values(), model.expert.state_dict().values()):
        assert torch.equal(a, b.to(torch.bfloat16).to(a.dtype))


def test_validation_sample_is_seeded():
    model = tiny_model(director_steps=2)
    model.network.eval()                       # as `validate` does (the expert has dropout)
    out = model.validation_sample(batch(), steps=3, seed=5)
    again = model.validation_sample(batch(), steps=3, seed=5)
    assert set(out) == {"input", "target", "target_prediction", "action"}
    assert out["action"].shape == (2, 10, 7) and out["target_prediction"].shape == (2, 3, SIZE, SIZE)
    assert all(torch.equal(out[k], again[k]) for k in out)
    from dawn.validation import sample_panels

    panels, caption = sample_panels(out, 2, labels=model.panel_labels)
    assert len(panels) == 2 and panels[0].dtype.name == "uint8"
    assert 3 * SIZE <= panels[0].shape[0] < 4 * SIZE   # observation / flows / arrows rows
    assert "DDIM 2 steps" in caption and "true flow (RAFT)" in caption


def test_expert_on_estimated_motion_validates_without_the_director():
    model = tiny_model(train="expert", motion="estimated", director_steps=2)
    model.network.eval()
    out = model.validation_sample(batch(), steps=3, seed=5)
    assert set(out) == {"input", "target", "action"}          # no director sample
    model.director.sample = None                          # would fail if it were called
    again = model.validation_sample(batch(), steps=3, seed=5)
    assert torch.equal(out["action"], again["action"])


def test_load_export_parts():
    source, fresh = tiny_model(), tiny_model()
    for p in source.expert.parameters():
        nn.init.ones_(p)
    unet_before = {k: v.clone() for k, v in fresh.director.unet.state_dict().items()}
    fresh.load_export(source.policy_state(), parts=("expert",))
    assert all((v == 1).all() for v in fresh.expert.state_dict().values()
               if v.is_floating_point())
    assert all(torch.equal(v, unet_before[k]) for k, v in fresh.director.unet.state_dict().items())


def test_stack_layout_trains_and_samples():
    """main above wrist: 2 SIZE x SIZE observations, latents SIZE/4 x SIZE/8."""
    model = tiny_model(image_size=(2 * SIZE, SIZE), motion_input="latent", director_steps=2)
    for part in ("director", "expert"):
        model.configure(train=part, director_steps=2)
        model.trainable_parameters()
        loss, _ = model.training_loss(batch(height=2 * SIZE))
        assert torch.isfinite(loss)
    model.configure(train="director", director_steps=2)
    model.network.eval()
    out = model.validation_sample(batch(height=2 * SIZE), steps=2, seed=1)
    assert out["target_prediction"].shape == (2, 3, 2 * SIZE, SIZE)
    assert model.motion_noise(1).shape == (1, 4, SIZE // 4, SIZE // 8)
    with pytest.raises(ValueError, match="image_size"):
        model.training_loss(batch(width=2 * SIZE))       # a pair into a stack model


def test_pair_layout_trains_and_samples():
    """main | wrist side by side: SIZE x 2 SIZE observations, latents SIZE/8 x SIZE/4."""
    model = tiny_model(image_size=(SIZE, 2 * SIZE), director_steps=2)
    for part in ("director", "expert"):
        model.configure(train=part, director_steps=2)
        model.trainable_parameters()
        loss, _ = model.training_loss(batch(width=2 * SIZE))
        assert torch.isfinite(loss)
    model.configure(train="director", director_steps=2)
    model.network.eval()
    out = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=1)
    assert out["target_prediction"].shape == (2, 3, SIZE, 2 * SIZE)
    assert model.motion_noise(1).shape == (1, 4, SIZE // 8, SIZE // 4)
    with pytest.raises(ValueError, match="image_size"):
        model.training_loss(batch())                     # a square image into a pair model


@pytest.mark.parametrize("train,motion", [("director", "estimated"), ("expert", "estimated"),
                                          ("expert", "predicted")])
def test_latent_motion_input(train, motion):
    """The expert reads [observation latent | motion latent] patches; predicted motion is the
    director's latent, never decoded."""
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train=train,
                       motion=motion, director_steps=2)
    assert model.reads_latent
    decoded = []
    decode = model.director.decode
    model.director.decode = lambda latent: decoded.append(1) or decode(latent)
    params = model.trainable_parameters()
    loss, _ = model.training_loss(batch(width=2 * SIZE))
    loss.backward()
    assert torch.isfinite(loss) and not decoded
    assert all(p.grad is None for p in model.director.vae.parameters())
    if train == "expert":
        assert model.expert.motion_in.weight.grad is not None
        assert {id(p) for p in params} == {id(p) for p in model.expert.parameters()}
    model.network.eval()
    out = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    again = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    assert torch.equal(out["action"], again["action"]) and out["action"].shape == (2, 10, 7)
    if "target_prediction" in out:                 # the panel decodes the director's latent
        assert out["target_prediction"].shape == (2, 3, SIZE, 2 * SIZE)


def test_latent_tokens_follow_the_grid():
    expert = tiny_expert("latent", (8, 16))
    context = expert.encode(torch.randn(2, 7, TEXT_WIDTH), torch.randn(2, TOKENS, TOKEN_DIM),
                            torch.randn(2, 8, 8, 16), torch.randn(2, 8))
    assert context.shape == (2, 7 + TOKENS + (8 // 2) * (16 // 2) + 1, 32)
    with pytest.raises(ValueError):
        tiny_expert("latent", (9, 16))


def test_vae_keeps_its_dtype():
    director = SD15Director(tiny_unet(), tiny_vae().half(), image_token_dim=TOKEN_DIM,
                            gradient_checkpointing=False)
    director.float()
    assert director.vae.dtype == torch.float16 and director.unet.dtype == torch.float32
    latent = director.encode(torch.rand(2, 3, SIZE, SIZE) * 2 - 1)
    assert latent.dtype == torch.float32


def test_cached_latents_skip_vae_and_flow():
    """data.latent_cache: the loss reads observation_latent / motion_latent, no VAE, no RAFT."""
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated")
    model.director.encode = lambda *a, **k: pytest.fail("VAE used")
    model.target_image = lambda *a, **k: pytest.fail("RAFT used")
    sample = batch(width=2 * SIZE)
    sample["observation_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    sample["motion_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    loss, _ = model.training_loss(sample)
    loss.backward()
    assert torch.isfinite(loss) and model.expert.motion_in.weight.grad is not None
    dino = tiny_model(train="expert", motion="estimated")
    with pytest.raises(ValueError, match="latent_cache"):
        dino.training_loss(dict(batch(), motion_latent=torch.zeros(2, 4, 4, 4),
                                observation_latent=torch.zeros(2, 4, 4, 4)))


@pytest.mark.parametrize("objective", ["v_zsnr", "eps"])
def test_objective_oracle_sampling(objective):
    """A predictor that knows the clean latent: DDIM lands on it. v_zsnr reaches zero SNR and
    starts at t = 999; its loss target is the velocity."""
    director = SD15Director(tiny_unet(), tiny_vae(), image_token_dim=TOKEN_DIM,
                            gradient_checkpointing=False, objective=objective)
    alphas = director.schedule.alphas_cumprod
    clean = torch.randn(2, 4, 4, 4) + 0.5

    def oracle(latent, observation_latent, timestep, tokens):
        alpha = alphas[int(timestep)]
        if objective == "eps":
            return (latent - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        noise = (latent - alpha.sqrt() * clean) / (1 - alpha).sqrt().clamp(min=1e-8) \
            if alpha < 1 - 1e-6 else latent * 0
        return alpha.sqrt() * noise - (1 - alpha).sqrt() * clean

    director.predict_noise = oracle
    director.encode = lambda images, scale=True: torch.zeros(images.shape[0], 4, 4, 4)
    director.condition = lambda text, tokens: torch.zeros(2, 1, 8)
    latent = director.sample(torch.zeros(2, 3, SIZE, SIZE), None, None, torch.randn(2, 4, 4, 4),
                             steps=10, decode=False)
    if objective == "v_zsnr":
        assert float(alphas[-1]) < 1e-8
        director.sampler.set_timesteps(10)
        assert int(director.sampler.timesteps[0]) == 999
    # eps (SD1.5's DDIM) stops at t = 0, not at the clean latent: ~3% noise is left
    assert torch.allclose(latent, clean, atol=1e-3 if objective == "v_zsnr" else 0.15), (latent - clean).abs().max()


def test_observation_only_input_never_runs_motion():
    """motion_input observation (no-motion ablation): the expert reads the observation latent
    alone (4 channels); neither RAFT nor the director runs, in training, validation or sampling."""
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="observation", train="expert",
                       motion="estimated", director_steps=2)
    assert model.reads_latent and not model.uses_motion
    assert model.expert.motion_in.in_channels == 4
    model.director.sample = lambda *a, **k: pytest.fail("director sampled")
    params = model.trainable_parameters()
    loss, _ = model.training_loss(batch(width=2 * SIZE))
    loss.backward()
    assert torch.isfinite(loss) and model.expert.motion_in.weight.grad is not None
    assert {id(p) for p in params} == {id(p) for p in model.expert.parameters()}
    sample = batch(width=2 * SIZE)               # cached latents: motion_latent is ignored
    sample["observation_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    sample["motion_latent"] = torch.full((2, 4, SIZE // 8, SIZE // 4), float("nan"))
    loss, _ = model.training_loss(sample)
    assert torch.isfinite(loss)
    model.network.eval()
    for motion in ("estimated", "predicted"):
        model.configure(train="expert", motion=motion, director_steps=2)
        out = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
        assert out["action"].shape == (2, 10, 7) and "target_prediction" not in out
    action, image = model.sample(model.observation(batch(width=2 * SIZE)),
                                     batch()["text_hidden_states"], batch()["proprio"],
                                     torch.randn(2, 10, 7), steps=2)
    assert action.shape == (2, 10, 7) and image is None


def test_motion_levels_train_sample_and_init():
    """expert motion_levels: noised oracle latents in training (levels skewed clean), t = 999
    runs no director, 0 < t < 999 re-noises, guidance against no motion, init from an expert
    without levels."""
    levels = dict(motion_levels=True, level_null=0.15, level_clean=0.35, level_power=2.0)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=levels)
    assert model.motion_levels
    drawn, predicted = model.sample_levels(20000)
    drawn = drawn.float()
    assert not predicted.any()                             # no sources: never the director
    assert abs((drawn == 999).float().mean() - 0.15) < 0.02
    assert (drawn == 0).float().mean() > 0.35 and drawn[(drawn > 0) & (drawn < 999)].median() < 300
    # zero terminal SNR: t = 999 is pure noise
    z, eps = torch.randn(2, 4, 4, 8), torch.randn(2, 4, 4, 8)
    assert torch.allclose(model.corrupt(z, torch.full((2,), 999), eps), eps, atol=1e-4)
    params = model.trainable_parameters()
    sample = batch(width=2 * SIZE)
    sample["observation_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    sample["motion_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    loss, _ = model.training_loss(sample)
    loss.backward()
    assert torch.isfinite(loss) and model.expert.level_embed[0].weight.grad is not None
    assert {id(p) for p in params} == {id(p) for p in model.expert.parameters()}
    model.network.eval()
    calls = []
    sample_director = model.director.sample
    model.director.sample = lambda *a, **k: calls.append(1) or sample_director(*a, **k)
    model.configure(train="expert", motion="predicted", director_steps=2, motion_level=999)
    none = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    assert not calls and none["action"].shape == (2, 10, 7)
    outs = {}
    for level, guidance in ((0, 1.0), (300, 1.0), (0, 2.0)):
        model.configure(train="expert", motion="predicted", director_steps=2,
                        motion_level=level, motion_guidance=guidance)
        outs[level, guidance] = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)["action"]
    assert calls and all(torch.isfinite(a).all() for a in outs.values())
    # the level embedding starts at zero: an expert with levels from one without = same actions
    plain = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated")
    leveled = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                         motion="estimated", expert_options=levels)
    leveled.director.load_state_dict(plain.director.state_dict())   # same tiny VAE
    leveled.image_encoder.load_state_dict(plain.image_encoder.state_dict())
    leveled.load_export({"expert": plain.expert.state_dict()}, parts=("expert",))
    for m in (plain, leveled):
        m.network.eval()
    a = plain.validation_sample(batch(width=2 * SIZE), steps=2, seed=5)["action"]
    b = leveled.validation_sample(batch(width=2 * SIZE), steps=2, seed=5)["action"]
    assert torch.allclose(a, b, atol=1e-5)


def test_validation_caches_truth_and_frozen_director():
    """Training the expert, validation computes RAFT's truth and the director's motion once per
    batch; a repeat gives the same actions without sampling the director again."""
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="predicted", director_steps=2)
    model.network.eval()
    calls, truths = [], []
    sample_director = model.director.sample
    model.director.sample = lambda *a, **k: calls.append(1) or sample_director(*a, **k)
    target = model.target_image
    model.target_image = lambda *a, **k: truths.append(1) or target(*a, **k)
    first = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    again = model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    other = model.validation_sample(batch(width=2 * SIZE, seed=4), steps=2, seed=3)
    assert torch.equal(first["action"], again["action"])
    assert len(calls) == 2 and len(truths) == 2           # the repeat hit the cache
    assert not torch.equal(first["action"], other["action"])


def test_one_motion_draw_per_sample():
    """stage=expert_ft's shares: 15% no motion, 35% clean oracle, 50% the director's (clean),
    nothing partly noised; the shares may not exceed 1; observation reads no motion."""
    options = dict(motion_levels=True, motion_sources=True, level_null=0.15, level_clean=0.35,
                   predicted_frac=0.5)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=options)
    level, predicted = model.sample_levels(40000)
    assert abs((level == 999).float().mean() - 0.15) < 0.01
    assert abs(predicted.float().mean() - 0.5) < 0.01
    assert abs(((level == 0) & ~predicted).float().mean() - 0.35) < 0.01
    assert (level[predicted] == 0).all() and ((level == 0) | (level == 999)).all()
    with pytest.raises(ValueError, match="> 1"):
        tiny_expert("latent", (SIZE // 8, SIZE // 4), **dict(options, level_clean=0.5))
    plain = tiny_expert("observation", (SIZE // 8, SIZE // 4), **options)
    assert not plain.motion_levels and not plain.motion_sources


def test_motion_sources_online_director_subset():
    """No predicted cache: the director samples the motion of a predicted_frac subset of the
    batch during training (tagged 1); the rest keep the oracle latent (tagged 0)."""
    options = dict(motion_levels=True, motion_sources=True, predicted_frac=0.5)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=options)
    calls, seen = [], []
    sample_director = model.director.sample
    model.director.sample = lambda o, *a, **k: calls.append(o.shape[0]) or sample_director(o, *a, **k)
    encode = model.expert.encode
    model.expert.encode = lambda *a, **k: seen.append(k.get("source")) or encode(*a, **k)
    model.trainable_parameters()
    torch.manual_seed(0)
    for _ in range(6):
        sample = batch(size=4, width=2 * SIZE)
        sample["observation_latent"] = torch.randn(4, 4, SIZE // 8, SIZE // 4)
        sample["motion_latent"] = torch.randn(4, 4, SIZE // 8, SIZE // 4)
        loss, _ = model.training_loss(sample)
        assert torch.isfinite(loss)
    taken = [int(s.sum()) for s in seen]
    assert sum(taken) == sum(calls) and 0 < sum(taken) < 24
    assert all(c > 0 for c in calls)


@pytest.mark.parametrize("objective", ["v_zsnr", "eps"])
def test_ddim_table_matches_diffusers_step(objective):
    """The director's DDIM loop (precomputed device scalars, CUDA-graph safe) gives exactly
    DDIMScheduler.step's samples."""
    director = SD15Director(tiny_unet(), tiny_vae(), image_token_dim=TOKEN_DIM,
                            gradient_checkpointing=False, objective=objective)
    director.eval()
    observation = torch.rand(2, 3, SIZE, SIZE) * 2 - 1
    text, tokens = torch.randn(2, 7, TEXT_WIDTH), torch.randn(2, TOKENS, TOKEN_DIM)
    noise = torch.randn(2, 4, SIZE // 8, SIZE // 8, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        mine = director.sample(observation, text, tokens, noise, steps=4, decode=False)
        cond = director.condition(text, tokens)
        obs = director.encode(observation, scale=False)
        director.sampler.set_timesteps(4)
        latent = noise.float()
        for t in director.sampler.timesteps:
            out = director.predict_noise(latent, obs, t, cond).float()
            latent = director.sampler.step(out, t, latent).prev_sample
    assert torch.equal(mine, latent)


def test_motion_sources_online_director_subset_without_cache():
    """The same without a latent cache (RAFT and the VAE online): the predicted_frac subset
    still gets the director's motion, tagged 1, in place of the oracle's."""
    options = dict(motion_levels=True, motion_sources=True, level_null=0.0, level_clean=0.5,
                   predicted_frac=0.5)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=options)
    calls, seen = [], []
    sample_director = model.director.sample
    model.director.sample = lambda o, *a, **k: calls.append(o.shape[0]) or sample_director(o, *a, **k)
    encode = model.expert.encode
    model.expert.encode = lambda t, o, motion, *a, **k: seen.append((k.get("source"), motion)) \
        or encode(t, o, motion, *a, **k)
    model.trainable_parameters()
    torch.manual_seed(0)
    sample = batch(size=4, width=2 * SIZE)
    oracle = model.motion_from_image(model.target_image(sample))
    for _ in range(6):
        loss, _ = model.training_loss(sample)
        assert torch.isfinite(loss)
        source, motion = seen[-1]                  # motion: [observation latent | motion latent]
        # the oracle's at t = 0 (the schedule's first step adds ~3% noise), or the director's
        same = (motion[:, 4:] - oracle).abs().flatten(1).mean(1) < 0.1
        assert same.tolist() == (source == 0).tolist()
    taken = [int(source.sum()) for source, _ in seen]
    assert sum(taken) == sum(calls) and 0 < sum(taken) < 24
    # all-predicted: every sample the director's, and the source embedding trains
    model.expert.predicted_frac, model.expert.level_clean = 1.0, 0.0
    loss, _ = model.training_loss(sample)
    loss.backward()
    assert seen[-1][0].tolist() == [1, 1, 1, 1] and model.expert.source_embed.weight.grad is not None


def test_motion_sources_tag_the_director_and_init():
    """expert motion_sources: sampling tags the director's motion 1, the oracle's 0; an expert
    without sources loads into one (zero source embedding: same actions)."""
    options = dict(motion_levels=True, motion_sources=True, level_null=0.0, level_clean=0.0,
                   predicted_frac=1.0)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=options)
    seen = []
    encode = model.expert.encode
    model.expert.encode = lambda *a, **k: seen.append(k.get("source")) or encode(*a, **k)
    model.trainable_parameters()
    sample = batch(width=2 * SIZE)
    sample["observation_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    sample["motion_latent"] = torch.randn(2, 4, SIZE // 8, SIZE // 4)
    loss, _ = model.training_loss(sample)          # predicted_frac 1: every sample the director's
    loss.backward()
    assert torch.isfinite(loss) and seen[-1].tolist() == [1, 1]
    assert model.expert.source_embed.weight.grad is not None
    model.network.eval()
    model.configure(train="expert", motion="predicted", director_steps=2)
    model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    assert seen[-1].tolist() == [1, 1]
    model.configure(train="expert", motion="estimated", director_steps=2)
    model.validation_sample(batch(width=2 * SIZE), steps=2, seed=3)
    assert seen[-1].tolist() == [0, 0]
    plain = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", expert_options=dict(motion_levels=True))
    joint = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", expert_options=dict(motion_levels=True, motion_sources=True))
    joint.director.load_state_dict(plain.director.state_dict())
    joint.image_encoder.load_state_dict(plain.image_encoder.state_dict())
    joint.load_export({"expert": plain.expert.state_dict()}, parts=("expert",))
    for m in (plain, joint):
        m.network.eval()
        m.configure(train="expert", motion="predicted", director_steps=2)
    a = plain.validation_sample(batch(width=2 * SIZE), steps=2, seed=5)["action"]
    b = joint.validation_sample(batch(width=2 * SIZE), steps=2, seed=5)["action"]
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("action_space", ["steps", "smile"])
def test_flow_objective_expert(action_space):
    """objective=flow: zero velocity at init, a finite weighted loss
    that trains, Euler sampling that follows an oracle velocity to the clean chunk; SMILE
    inherits it; an unknown objective is refused."""
    expert = tiny_expert(objective="flow", action_space=action_space)
    context = expert.encode(torch.randn(2, 7, TEXT_WIDTH), torch.randn(2, TOKENS, TOKEN_DIM),
                            torch.randn(2, TOKENS, TOKEN_DIM), torch.randn(2, 8))
    assert torch.equal(expert.network(context, torch.randn(2, 10, 7), torch.rand(2)),
                       torch.zeros(2, 10, 7))
    pad = torch.zeros(2, 10, dtype=torch.bool)
    pad[0, 6:] = True
    loss = expert.loss(context, torch.rand(2, 10, 7) * 2 - 1, pad)
    loss.backward()
    assert torch.isfinite(loss) and expert.action_out.weight.grad.abs().sum() > 0
    if action_space == "steps":
        clean, noise = torch.randn(2, 10, 7), torch.randn(2, 10, 7)
        expert.network = lambda context, x, sigma: noise - clean
        assert torch.allclose(expert.sample(context, noise, steps=6), clean, atol=1e-5)
        # guidance on the velocity: w = 1 is the conditional run
        assert torch.allclose(expert.sample(context, noise, steps=6, uncond_context=context,
                                            guidance=2.0), clean, atol=1e-5)
    with pytest.raises(ValueError, match="objective"):
        tiny_expert(objective="ddpm")


def test_flow_expert_in_the_model():
    """The flow expert trains and samples inside Dawn, with motion levels and guidance."""
    options = dict(objective="flow", motion_levels=True, level_null=0.15, level_clean=0.85)
    model = tiny_model(image_size=(SIZE, 2 * SIZE), motion_input="latent", train="expert",
                       motion="estimated", director_steps=2, expert_options=options)
    model.trainable_parameters()
    loss, _ = model.training_loss(batch(width=2 * SIZE))
    loss.backward()
    assert torch.isfinite(loss)
    model.network.eval()
    model.configure(train="expert", motion="estimated", director_steps=2, motion_guidance=1.5)
    out = model.validation_sample(batch(width=2 * SIZE), steps=3, seed=1)
    assert out["action"].shape == (2, 10, 7) and torch.isfinite(out["action"]).all()
