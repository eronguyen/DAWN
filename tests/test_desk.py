"""CALVIN desk recolouring (dawn/data/calvin/desk.py)."""

import numpy as np

from dawn.data.calvin import desk as dk
from dawn.data.common import sample as cd


def _desk_scene(size=224):
    """A wood-coloured desk with shading, a red, a blue and a pink block, on a grey floor."""
    rng = np.random.default_rng(0)
    frame = np.full((size, size, 3), 200, np.uint8)
    shade = np.linspace(0.7, 1.0, size)[None, :, None] * rng.uniform(0.95, 1.0, (size, size, 1))
    desk = slice(size // 5, 4 * size // 5)
    frame[desk, desk] = (np.array([222, 172, 110]) * shade)[desk, desk]
    blocks = {(255, 0, 0): size // 3, (0, 0, 255): size // 2, (255, 0, 255): 2 * size // 3}
    for colour, left in blocks.items():
        frame[size // 2:size // 2 + size // 12, left:left + size // 12] = colour
    return frame, blocks


def test_desk_recolour_changes_only_the_wood():
    frame, blocks = _desk_scene()
    gripper = _desk_scene(84)[0]
    mask = dk.desk_mask(frame)
    assert 0.3 < (mask == 1).mean() < 0.4 and mask[:20].max() == 0      # the desk, not the floor
    for seed in range(8):
        desk = dk.sample_desk(np.random.default_rng(seed), frame)
        for image, grain in ((frame, desk["grain"]), (gripper, None)):
            out = dk.recolour_desk(image, desk, grain)
            wood = dk.desk_mask(image)
            assert np.array_equal(out[wood == 0], image[wood == 0])
            assert np.abs(out[wood == 1].astype(int) - image[wood == 1].astype(int)).mean() > 5
            for colour in blocks:                                        # every block pixel
                block = (image == colour).all(-1)
                assert block.sum() > 30 and (out[block] == colour).all()
        # one wood per sample, the same on every call; without it (and the jitter) the views differ
        parameters = dict(cd.sample_augmentation(np.random.default_rng(seed)),
                          recolour=dk.DeskRecolour(desk))
        for layout in ("pair", "stack"):
            view = cd.observation_image(frame, gripper, parameters, layout=layout)
            assert np.array_equal(view, cd.observation_image(frame, gripper, parameters, layout=layout))
            assert not np.array_equal(
                view, cd.observation_image(frame, gripper, dict(parameters, recolour=None), layout=layout))
            plain = cd.observation_image(frame, gripper, dict(parameters, colour=None, recolour=None),
                                         layout=layout)
            wood = cd.observation_image(frame, gripper, dict(parameters, colour=None), layout=layout)
            assert not np.array_equal(plain, wood)
    assert dk.sample_desk(np.random.default_rng(0), np.full((224, 224, 3), 200, np.uint8)) is None


def test_calvin_dataset_desk_option():
    """CalvinFrameDataset(desk_recolour): p = 1 recolours every sample with wood in view;
    p = 0 (the default) draws exactly as before; the flow pair never carries it."""
    from dawn.data.calvin.frame import CalvinFrameDataset

    frame = _desk_scene()[0]

    stub = CalvinFrameDataset.__new__(CalvinFrameDataset)      # the augmentation alone
    stub.colour_jitter = {}
    for p, expected in ((1.0, True), (0.0, False)):
        stub.desk_recolour = p
        parameters = stub.augmentation(np.random.default_rng(1), frame)
        assert ("recolour" in parameters) is expected
    stub.desk_recolour = 0.0
    assert stub.augmentation(np.random.default_rng(3), frame) == cd.sample_augmentation(
        np.random.default_rng(3))
