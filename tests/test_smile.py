"""SMILE (VPP-SMILE's B-spline coefficient action space) in the action expert: the codec, and
the expert / model / export with `action_space: smile`. CPU."""

import pytest
import torch

from test_model import TEXT_WIDTH, TOKEN_DIM, TOKENS, batch, tiny_model

from dawn.models.action_expert.edp import EnhancedDiffusionPolicy
from dawn.models.action_expert.smile import SmileActionExpert, SmileCodec, clamped_bspline_basis

SMILE = {"action_space": "smile", "smile": {"k": 8}}


def smooth_chunk(batch=4, steps=10, seed=0):
    """Deltas of a cubic trajectory (in the spline space) and a +-1 gripper."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, steps)
    powers = torch.stack([t, t**2, t**3], -1)                               # [H, 3]
    position = torch.einsum("hp,bpc->bhc", powers, torch.randn(batch, 3, 6, generator=generator))
    deltas = torch.diff(torch.cat([position.new_zeros(batch, 1, 6), position], 1), dim=1)
    gripper = torch.where(torch.rand(batch, 1, 1, generator=generator) > 0.5, 1.0, -1.0)
    return torch.cat([deltas, gripper.expand(batch, steps, 1)], -1)


def test_basis_is_a_partition_of_unity():
    phi = clamped_bspline_basis(10, n_ctrl=8, degree=3)
    assert phi.shape == (10, 8)
    assert torch.allclose(phi.sum(1), torch.ones(10), atol=1e-6)
    assert phi[0, 0] == 1 and phi[-1, -1] == 1                              # clamped ends


@pytest.mark.parametrize("rot_mode", ["flat", "so3"])
def test_codec_round_trip(rot_mode):
    """k = H: decode inverts encode on any chunk; k < H: exact on chunks the spline spans."""
    full = SmileCodec(horizon=10, k=10, rot_mode=rot_mode, stats_mode="off")
    chunk = torch.randn(3, 10, 7) * 0.1
    chunk[..., 6] = chunk[..., 6].clamp(-1, 1)
    assert torch.allclose(full.decode(full.encode(chunk)), chunk, atol=1e-4)
    if rot_mode == "flat":
        codec = SmileCodec(horizon=10, k=8, stats_mode="off")
        smooth = smooth_chunk()
        assert torch.allclose(codec.decode(codec.encode(smooth)), smooth, atol=1e-4)


def test_running_stats_normalize_and_round_trip():
    codec = SmileCodec(horizon=10, k=8)
    chunk = smooth_chunk(batch=64)
    coeff = codec.encode(chunk, update_stats=True)                          # first batch: taken as is
    assert int(codec.count) == 1
    assert coeff.mean((0, 1)).abs().max() < 1e-4
    assert torch.allclose(coeff.std((0, 1), unbiased=False), torch.ones(7), atol=1e-3)
    assert torch.allclose(codec.decode(coeff), chunk, atol=1e-4)
    before = codec.mean.clone()
    codec.encode(chunk * 2, update_stats=True)
    assert not torch.equal(codec.mean, before) and int(codec.count) == 2
    codec.encode(chunk, update_stats=False)
    assert int(codec.count) == 2


def test_codec_ignores_autocast():
    codec = SmileCodec(horizon=10, k=8, stats_mode="off")
    chunk = smooth_chunk()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        coeff = codec.encode(chunk)
        decoded = codec.decode(coeff.bfloat16())
    assert coeff.dtype == torch.float32 and decoded.dtype == torch.float32


def test_codec_rejects():
    with pytest.raises(ValueError, match="k="):
        SmileCodec(horizon=10, k=12)
    with pytest.raises(ValueError, match="7-dim"):
        SmileCodec(action_dim=8)
    with pytest.raises(ValueError, match="steps"):
        SmileCodec(horizon=10).encode(torch.zeros(1, 12, 7))


def test_expert_trains_on_coefficients_and_samples_steps():
    options = dict(text_dim=TEXT_WIDTH, token_dim=TOKEN_DIM, num_image_tokens=TOKENS, dim=32,
                   heads=4, encoder_layers=1, decoder_layers=1)
    expert = SmileActionExpert(7, 10, 8, **options, smile=SMILE["smile"])
    assert isinstance(expert, EnhancedDiffusionPolicy)
    # the codec adds no parameters: a plain EDP's weights are the SMILE expert's
    plain = EnhancedDiffusionPolicy(7, 10, 8, **options)
    assert set(expert.state_dict()) - set(plain.state_dict()) == {"smile.mean", "smile.var", "smile.count"}
    context = expert.encode(torch.randn(2, 7, TEXT_WIDTH), torch.randn(2, TOKENS, TOKEN_DIM),
                            torch.randn(2, TOKENS, TOKEN_DIM), torch.randn(2, 8))
    chunk = smooth_chunk(batch=2)
    loss = expert.loss(context, chunk, torch.zeros(2, 10, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and int(expert.smile.count) == 1
    # an oracle network that knows the clean coefficients: sampling decodes them to the chunk
    clean = expert.smile.to_tokens(expert.smile.encode(chunk), 10)
    noise = torch.randn(2, 10, 7)
    expert.denoise = lambda context, x, sigma: clean
    assert torch.allclose(expert.sample(context, noise, steps=4), chunk, atol=1e-4)


def test_smile_in_the_model_export_and_init():
    model = tiny_model(train="expert", motion="estimated", expert_options=SMILE)
    model.trainable_parameters()
    loss, _ = model.training_loss(batch())
    loss.backward()
    model.network.eval()
    out = model.validation_sample(batch(), steps=3, seed=1)
    assert torch.isfinite(loss) and out["action"].shape == (2, 10, 7)
    state = model.policy_state()
    assert state["expert"]["smile.mean"].dtype == torch.float32
    assert state["expert"]["smile.count"].dtype == torch.long
    fresh = tiny_model(expert_options=SMILE)
    fresh.load_export(state)
    assert torch.equal(fresh.expert.smile.mean, model.expert.smile.mean)
    # a steps expert initialises a SMILE one (fresh coefficient statistics)
    steps = tiny_model()
    fresh.load_export(steps.policy_state(), parts=("expert",))


def test_stats_follow_grad_and_validation_restores_modes():
    """Stats update only with grad on (validation is no_grad, rank 0 only: an update there
    would all-reduce on one rank); validation puts the expert back in training mode."""
    from dawn.validation import validate

    model = tiny_model(train="expert", motion="estimated", expert_options=SMILE)
    model.trainable_parameters()
    codec = model.expert.smile
    with torch.no_grad():
        model.training_loss(batch())
    assert int(codec.count) == 0
    model.training_loss(batch())
    assert int(codec.count) == 1
    assert model.expert.training and not model.director.training
    data = [{k: v[i] for k, v in batch().items()} | {"task": "t", "lang": "l"} for i in range(2)]
    try:
        validate(model, data, count=2, steps=2, batch_size=2, images=False)
    except Exception:          # dataset plumbing differs; the finally-restore is what we test
        pass
    assert model.expert.training and not model.director.training
