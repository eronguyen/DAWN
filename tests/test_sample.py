"""The observation layouts (pair, stack), augmentation, flow <-> HSV, normalisation,
and the policy's view of the simulator frames."""

import numpy as np
import pytest
import torch

from dawn.data.common import sample as cd
from dawn.data.common import layout as cl
from dawn.models import pixel_motion as fl


# ----------------------------------------------------------------------------- layouts
def test_pair_and_stack_slots():
    static = np.full((224, 224, 3), 200, np.uint8)
    gripper = np.full((84, 84, 3), 90, np.uint8)
    pair = cd.observation_image(static, gripper)
    assert pair.shape == (256, 512, 3) and pair.dtype == np.uint8
    assert (pair[:, :256] == 200).all() and (pair[:, 256:] == 90).all()
    stack = cd.observation_image(static, gripper, layout="stack")
    assert stack.shape == (512, 256, 3)
    assert (stack[:256] == 200).all() and (stack[256:] == 90).all()
    assert cl.observation_shape(256, "pair") == (256, 512) and cl.observation_shape(128, "stack") == (256, 128)
    assert cl.view_slots(256, 512) == [(0, 0, 256, 256), (0, 256, 256, 256)]
    assert cl.view_slots(512, 256) == [(0, 0, 256, 256), (256, 0, 256, 256)]
    wide = cl.view_boxes(512, 256, aspect=16 / 9)        # DROID: bars above and below
    assert wide == [(56, 0, 144, 256), (312, 0, 144, 256)]
    with pytest.raises(ValueError):
        cl.compose(static, layout="canvas")              # the square canvas is gone
    with pytest.raises(ValueError):
        cl.view_slots(384, 384)


def test_letterbox_keeps_aspect_ratio():
    wide = np.full((180, 320, 3), 255, np.uint8)
    out = cl.letterbox(wide, 320, 240)
    assert (out[30:210] == 255).all() and (out[:30] == 0).all() and (out[210:] == 0).all()
    assert (cl.letterbox(None, 160, 120) == 0).all()
    assert (cl.letterbox(np.full((240, 320, 3), 7, np.uint8), 320, 240) == 7).all()


@pytest.mark.parametrize("layout", ["pair", "stack"])
def test_augmentation_keeps_black_black(layout):
    """16:9 views (DROID) leave bars in their slots: the colour jitter never touches them,
    the main view is never dropped, a dropped wrist is black."""
    rng = np.random.default_rng(0)
    static = rng.integers(1, 256, size=(180, 320, 3), dtype=np.uint8)
    gripper = rng.integers(1, 256, size=(180, 320, 3), dtype=np.uint8)
    for seed in range(20):
        parameters = cd.sample_augmentation(np.random.default_rng(seed))
        for drop in (False, True):
            image = cd.observation_image(static, gripper, parameters, drop_wrist=drop, layout=layout)
            (top, left, height, width), wrist = cl.view_boxes(*image.shape[:2], aspect=16 / 9)
            bars = np.ones(image.shape[:2], bool)
            bars[top - 1:top + height + 1, left:left + width] = False      # +-1 px: resampling
            wtop, wleft, wheight, wwidth = wrist
            bars[wtop - 1:wtop + wheight + 1, wleft:wleft + wwidth] = False
            assert (image[bars] == 0).all()
            assert image[top:top + height, left:left + width].any()
            assert image[wtop:wtop + wheight, wleft:wleft + wwidth].any() != drop
    assert np.array_equal(cd.observation_image(static, gripper), cd.observation_image(static, gripper))


class ShiftFlow:
    """Stands in for RAFT: every pixel moves 3 px right, 4 px down."""

    mag_norm = 64.0

    def flow(self, start, end):
        flow = torch.zeros(start.shape[0], 2, *start.shape[1:3])
        flow[:, 0], flow[:, 1] = 3.0, 4.0
        return flow


def test_pair_flow_covers_both_views():
    """The pair layout (main | wrist, 256 x 512): both views carry the flow, a dropped wrist
    none; the stack (main above wrist) the same, transposed."""
    rng = np.random.default_rng(3)
    static = rng.integers(1, 256, size=(224, 224, 3), dtype=np.uint8)
    gripper = rng.integers(1, 256, size=(84, 84, 3), dtype=np.uint8)
    full = cd.observation_image(static, gripper, size=256, layout="pair")
    no_wrist = cd.observation_image(static, gripper, drop_wrist=True, size=256, layout="pair")
    assert full.shape == (256, 512, 3) and (no_wrist[:, 256:] == 0).all()
    pair = torch.from_numpy(np.stack([np.stack([full, full]), np.stack([no_wrist, no_wrist])]))
    speed = fl.hsv_rgb_to_flow((fl.observation_flow(ShiftFlow(), pair) + 1) / 2).norm(dim=1)
    assert speed.shape == (2, 256, 512)
    assert torch.allclose(speed[:, :, :256], torch.full_like(speed[:, :, :256], 5.0), atol=0.05)
    assert torch.allclose(speed[0, :, 256:], torch.full_like(speed[0, :, 256:], 5.0), atol=0.05)
    assert (speed[1, :, 256:].abs() < 1e-3).all()
    full = cd.observation_image(static, gripper, layout="stack")
    no_wrist = cd.observation_image(static, gripper, drop_wrist=True, layout="stack")
    pair = torch.from_numpy(np.stack([np.stack([full, full]), np.stack([no_wrist, no_wrist])]))
    speed = fl.hsv_rgb_to_flow((fl.observation_flow(ShiftFlow(), pair) + 1) / 2).norm(dim=1)
    assert speed.shape == (2, 512, 256)
    assert torch.allclose(speed[:, :256], torch.full_like(speed[:, :256], 5.0), atol=0.05)
    assert torch.allclose(speed[0, 256:], torch.full_like(speed[0, 256:], 5.0), atol=0.05)
    assert (speed[1, 256:].abs() < 1e-3).all()


def test_policy_view_matches_unaugmented_training_view():
    from dawn.policy import observation_view

    rng = np.random.default_rng(1)
    static = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    gripper = rng.integers(0, 256, size=(84, 84, 3), dtype=np.uint8)
    assert np.array_equal(observation_view({"layout": "stack", "image_size": 256}, static, gripper),
                          cd.observation_image(static, gripper, layout="stack"))
    pair = {"layout": "pair", "image_size": 256}
    assert np.array_equal(observation_view(pair, static, gripper),
                          cd.observation_image(static, gripper, size=256, layout="pair"))
    small = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)   # the simulator's size
    assert observation_view(pair, small, gripper).shape == (256, 512, 3)


# ----------------------------------------------------------------------------- helpers
def test_hsv_flow_round_trip_and_uint8_quantisation():
    generator = torch.Generator().manual_seed(0)
    flow = torch.randn(4, 2, 32, 32, generator=generator) * 15
    flow[0] = 0
    rgb = fl.flow_to_hsv_rgb(flow)
    assert torch.equal(rgb[0], torch.ones_like(rgb[0]))  # zero motion is white
    assert (fl.hsv_rgb_to_flow(rgb) - flow).norm(dim=1).max() < 1e-2
    quantised = (rgb * 255).round() / 255
    assert (fl.hsv_rgb_to_flow(quantised) - flow).norm(dim=1).mean() < 0.5
    large = torch.tensor([[100.0, 0.0]]).view(1, 2, 1, 1)
    assert torch.allclose(fl.hsv_rgb_to_flow(fl.flow_to_hsv_rgb(large)).norm(dim=1),
                          torch.tensor(64.0), atol=1e-3)  # magnitude clips at mag_norm


def test_action_chunk_padding():
    actions = np.arange(12, dtype=np.float32)[:, None].repeat(7, 1)
    chunk, padding = cd.action_chunk(actions, 5, 10)
    assert chunk[:, 0].tolist() == [5, 6, 7, 8, 9, 10, 11, 11, 11, 11]
    assert padding.tolist() == [False] * 7 + [True] * 3
    chunk, padding = cd.action_chunk(actions, 5, 10, offset=1)
    assert chunk[0, 0] == 6 and padding.sum() == 4


def test_minmax_normalisation():
    stats = {"proprio": {"min": [0.0] * 8, "max": [2.0] * 8},
             "actions": {"min": [-1] * 7, "max": [1] * 7}}
    proprio, actions = cd.normalize(np.ones((3, 15)), np.full((3, 7), 0.5), stats)
    assert proprio.shape == (3, 8) and np.allclose(proprio, 0.0) and np.allclose(actions, 0.5)


def test_colour_jitter_ranges_configurable():
    """colour_jitter overrides the ranges with the same draws (default unchanged); a neutral
    hue range leaves hue alone; the flow pair is never jittered."""
    import numpy as np
    from PIL import Image

    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    assert cd.sample_augmentation(rng_a) == cd.sample_augmentation(rng_b, None)
    mild = {"hue": (0.0, 0.0), "saturation": (0.9, 1.1)}
    rng = np.random.default_rng(3)
    for _ in range(50):
        p = cd.sample_augmentation(rng, mild)
        colour = dict(p["colour"])
        assert colour["hue"] == 0.0 and 0.9 <= colour["saturation"] <= 1.1
        assert 0.7 <= colour["brightness"] <= 1.3
    frame = np.zeros((64, 64, 3), np.uint8)
    frame[:, :32] = (200, 30, 30)                      # red
    out = cd.apply_augmentation(frame, cd.CENTER, [("hue", 0.0)])
    hue = np.asarray(Image.fromarray(out).convert("HSV"))[..., 0]
    assert np.array_equal(out, cd.apply_augmentation(frame, cd.CENTER, None))
    assert int(hue[:, :20].max()) <= 2                 # still red



def test_video_frame_stacks_rgb_hsv_arrows_vertically():
    """Rollout video frames: observation, HSV flow, arrows top to bottom, then the strip;
    a target of another size is fitted to the observation; sizes stay multiples of 16."""
    from evaluation.calvin.videos import video_frame

    observation = np.full((256, 512, 3), 10, np.uint8)
    flow = np.full((256, 512, 3), 200, np.uint8)
    frame = video_frame(observation, flow, "open the drawer", flow_mag_norm=64.0)
    assert frame.shape[1] == 512 and frame.shape[0] % 16 == 0 and frame.shape[0] >= 3 * 256
    assert (frame[:256] == 10).all() and (frame[256:512] == 200).all()
    small = video_frame(observation, np.full((128, 256, 3), 200, np.uint8), "x", flow_mag_norm=64.0)
    assert small.shape == frame.shape
    plain = video_frame(observation, None, "x")
    assert plain.shape[1] == 512 and plain.shape[0] < 256 + 64


def test_all_proprio_columns_and_wrapped_angles(tmp_path):
    """data.proprio: other columns than the stored [6:14] get statistics over every training
    frame (cached); the euler columns wrap around their circular mean (roll at +-pi stays
    continuous); the stored columns keep global_stats.json as it is."""
    import json

    rng = np.random.default_rng(0)
    proprio = rng.uniform(-1, 1, (200, 15))
    proprio[:, 3] = np.pi - 0.05 + rng.uniform(-0.1, 0.1, 200)       # roll around pi ...
    proprio[proprio[:, 3] > np.pi, 3] -= 2 * np.pi                    # ... stored in (-pi, pi]
    (tmp_path / "sessions").mkdir()
    np.savez(tmp_path / "sessions" / "0", proprio=proprio, actions=np.zeros((200, 7)))
    (tmp_path / "manifest.json").write_text(json.dumps({"sessions": [{"file": "sessions/0"}]}))
    stored = {"proprio": {"min": [0.0] * 8, "max": [1.0] * 8}, "proprio_indices": list(range(6, 14)),
              "actions": {"min": [-1] * 7, "max": [1] * 7}}
    (tmp_path / "global_stats.json").write_text(json.dumps(stored))
    assert cd.proprio_stats(tmp_path)["proprio"] == stored["proprio"]
    assert cd.proprio_stats(tmp_path, range(6, 14))["proprio"] == stored["proprio"]
    assert not (tmp_path / cd.PROPRIO_CACHE).exists()                # nothing computed
    every = cd.proprio_stats(tmp_path, cd.PROPRIO_ALL)
    assert (tmp_path / cd.PROPRIO_CACHE).exists() and every["proprio_indices"] == list(range(15))
    assert abs(abs(every["angles"]["centre"][0]) - np.pi) < 0.1
    low, high = every["proprio"]["min"][3], every["proprio"]["max"][3]
    assert high - low < 0.25                                          # not -pi .. pi
    normalized, _ = cd.normalize(proprio, np.zeros((200, 7)), every)
    assert normalized.shape == (200, 15) and np.abs(normalized).max() <= 1.0 + 1e-5
    assert np.abs(np.diff(normalized[:, 3])).max() < 2.0 and normalized[:, 3].std() > 0.2
    some = cd.proprio_stats(tmp_path, [0, 1, 2, 14])                 # from the cache
    assert some["proprio"]["min"] == [every["proprio"]["min"][i] for i in (0, 1, 2, 14)]
