"""EpisodeDataset on episodic (DROID-style) data: every frame once, one of the episode's
instructions per sample, targets clamped at the episode's end; and the builder joining it
with CALVIN play data (each folder its own class, samples with the same keys)."""

import json
from functools import partial

import numpy as np
import pytest
from torch.utils.data import default_collate

from dawn.data.builder import build_datasets
from dawn.data.calvin.frame import CalvinFrameDataset
from dawn.data.episode import EpisodeDataset, JointDataset
from test_calvin_frame import (TEXT_SHAPE, data, frame_image, future_frame,  # noqa: F401  (data: fixture)
                               write_packed, write_text)

# episodes (start, end inclusive) and their instructions; the third has none
EPISODES = [((0, 59), ["Close the drawer", "Close the drawer completely", "close it"]),
            ((100, 139), ["Pick up the cup"]),
            ((200, 229), [])]
INVALID = [120]


def write_episodes(root, episodes=EPISODES, labels=None):
    (root / "sessions").mkdir(parents=True)
    rng = np.random.default_rng(0)
    sessions, rows = [], []
    for (start, end), langs in episodes:
        n, frames = end - start + 1, np.arange(start, end + 1)
        write_packed(root / f"sessions/{start:07d}", np.stack([frame_image(f, 224) for f in frames]),
                     np.stack([frame_image(f + 1, 84) for f in frames]),
                     rng.uniform(-1, 1, (n, 15)).astype(np.float32),
                     rng.uniform(-1, 1, (n, 7)).astype(np.float32))
        sessions.append({"file": f"sessions/{start:07d}", "start": start, "end": end, "frames": n})
        rows += [(start, end, lang) for lang in langs]
    rows = labels if labels is not None else rows
    np.savez(root / "labels.npz", start=np.array([r[0] for r in rows], np.int64),
             end=np.array([r[1] for r in rows], np.int64), task=np.zeros(len(rows), np.int64),
             source=np.zeros(len(rows), np.int64), lang=np.array([r[2] for r in rows], dtype=str))
    (root / "manifest.json").write_text(json.dumps(
        {"format": "packed", "sessions": sessions, "tasks": ["droid"], "invalid": INVALID}))
    (root / "global_stats.json").write_text(json.dumps(
        {"proprio": {"min": [-1.0] * 8, "max": [1.0] * 8},
         "actions": {"min": [-1.0] * 7, "max": [1.0] * 7}}))
    (root / "annotations.json").write_text(json.dumps({"train": {}, "eval": {}}))
    return write_text(root / "text_cache_clip", {"", *(lang for _, langs in episodes for lang in langs)})


@pytest.fixture(scope="module")
def episodic(tmp_path_factory):
    root = tmp_path_factory.mktemp("droid") / "episodes"
    return root, write_episodes(root)


def make(root, **kw):
    options = dict(text_shape=TEXT_SHAPE, target="future_rgb", k=10, augment=False)
    return EpisodeDataset(root, **dict(options, **kw))


def test_every_frame_once(episodic):
    root, _ = episodic
    dataset = make(root)
    reach = max(dataset.k, dataset.action_horizon - 1)
    expected = [t for (start, end), _ in EPISODES for t in range(start, end)   # last: no action
                if not any(t <= bad <= t + reach for bad in INVALID)]
    assert dataset.plan_frame.tolist() == expected and len(dataset) == len(expected)
    assert dataset.summary() == {"samples": len(expected), "episodes": 3, "labelled_episodes": 2,
                                 "labels": 4}


def test_instruction_among_the_episode_and_target_at_its_end(episodic):
    root, codes = episodic
    dataset = make(root, k=25)
    seen = {}
    for index in range(len(dataset)):
        frame = int(dataset.plan_frame[index])
        (start, end), langs = next(e for e in EPISODES if e[0][0] <= frame <= e[0][1])
        for _ in range(4 if len(langs) > 1 else 1):
            sample = dataset[index]
            assert future_frame(sample) == min(frame + 25, end) % 251
            text = float(sample["text_hidden_states"][0, 0])
            seen.setdefault(start, set()).add(text)
            assert (int(sample["play_label"]) == -1) == (not langs)
    assert seen[0] == {codes[lang] for lang in EPISODES[0][1]}        # every paraphrase drawn
    assert seen[100] == {codes["Pick up the cup"]} and seen[200] == {codes[""]}
    fixed = make(root, paraphrase=False)
    assert {float(fixed[i]["text_hidden_states"][0, 0]) for i in range(20)} == {codes["Close the drawer"]}
    assert fixed.instruction_at(0) == "Close the drawer" and fixed.instruction_at(len(fixed) - 1) == ""
    dropped = make(root, text_drop=1.0)
    assert float(dropped[0]["text_hidden_states"][0, 0]) == codes[""]


def test_windows_inside_episodes_are_refused(tmp_path):
    root = tmp_path / "windows"
    write_episodes(root, labels=[(10, 30, "a window")])
    with pytest.raises(ValueError, match="CalvinFrameDataset"):
        make(root)


def test_builder_joins_calvin_and_episodes(episodic, data):  # noqa: F811  (the fixture)
    """CALVIN read by CalvinFrameDataset, the episodic folder by EpisodeDataset (as a
    {root, dataset} entry or a bare path): one concatenation whose samples collate together;
    the validation split of each read with its class's held-out options."""
    root, _ = episodic
    calvin = partial(CalvinFrameDataset, text_cache=data["text"], labels="official")
    for entry in ({"root": str(root), "dataset": partial(EpisodeDataset)}, str(root)):
        built = build_datasets(root=str(data["play"]), dataset=calvin, extra=[entry], val_every=0)
        assert isinstance(built.train, JointDataset)
        main, droid = built.train.datasets
        assert type(main) is CalvinFrameDataset and type(droid) is EpisodeDataset
        assert main.labels == "official" and droid.target == main.target == "flow"
    options = dict(text_shape=TEXT_SHAPE, target="flow", augment=True)
    joint = JointDataset([("calvin", CalvinFrameDataset(data["play"], text_cache=data["text"], **options)),
                          ("droid", EpisodeDataset(root, **options))])
    batch = default_collate([joint[0], joint[len(joint) - 1]])
    assert batch["flow_pair"].shape == (2, 2, 256, 512, 3) and batch["play_label"].shape == (2,)
    assert set(joint.summary()) == {"calvin", "droid"}
    assert EpisodeDataset.HELD_OUT == {} and CalvinFrameDataset.HELD_OUT["labels"] == "official"
