"""CalvinFrameDataset on CALVIN-style play data: segment ends, invalid frames, the sampling plans, the flow pair,
latent caches and validation splits. Synthetic sessions whose pixels encode the frame number,
stored as lossless PNG frames (kind FINAL) so values survive."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from dawn.data.calvin import frame as cp
from dawn.data.common import sample as ds
from dawn.data.common import packed
from dawn.models.encoder.clip import text_key

TEXT_SHAPE = (4, 8)
TASKS = ["open_drawer", "push_into_drawer", "turn_on_led"]
PHRASES = {"open_drawer": ["open the drawer", "pull the handle"],
           "push_into_drawer": ["push the block into the drawer"],
           "turn_on_led": ["turn on the led", "switch on the green light"]}
# two sessions, global frame ids; labels (start, end inclusive, task, source, lang)
SESSIONS = [(100, 299), (400, 520)]
LABELS = [(110, 160, 0, cp.OFFICIAL, "open the drawer"),
          (150, 214, 1, cp.OFFICIAL, "push the block into the drawer"),
          (230, 270, 2, cp.ORACLE, ""),
          (420, 484, 2, cp.OFFICIAL, "switch on the green light"),
          (470, 510, 0, cp.ORACLE, "")]
INVALID = [450]


def frame_image(frame, size):
    """Constant image whose value is the frame number (mod 251); gripper value + 1."""
    return np.full((size, size, 3), frame % 251, np.uint8)


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def write_packed(stem, static, gripper, proprio, actions):
    """One packed session (dawn/data/common/packed.py), every frame a lossless PNG."""
    arrays = {"proprio": proprio, "actions": actions}
    depth = {"depth_static": np.zeros((len(static), 200, 200), np.uint16),
             "depth_gripper": np.zeros((len(static), 84, 84), np.uint16)}
    for stream, frames in (("static", static), ("gripper", gripper), *depth.items()):
        blobs = [png(frame) for frame in frames]
        with open(f"{stem}.{packed.SUFFIX[stream]}", "wb") as f:
            f.write(b"".join(blobs))
        arrays[f"{stream}_offsets"] = np.concatenate([[0], np.cumsum([len(b) for b in blobs])])
        if not stream.startswith("depth"):
            arrays[f"{stream}_kind"] = np.full(len(frames), packed.FINAL, np.uint8)
    np.savez(f"{stem}.npz", **arrays)


def write_text(cache, strings):
    cache.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(sorted(strings)):
        np.savez(cache / f"{text_key(text)}.npz",
                 hidden_states=np.full(TEXT_SHAPE, float(i), np.float32),
                 attention_mask=np.ones(TEXT_SHAPE[0], bool))
    return {text: float(i) for i, text in enumerate(sorted(strings))}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("calvin")
    play = root / "play"
    (play / "sessions").mkdir(parents=True)
    rng = np.random.default_rng(0)
    stats = {"proprio": {"min": [-1.0] * 8, "max": [1.0] * 8},
             "actions": {"min": [-1.0] * 7, "max": [1.0] * 7}}
    phrases = {t: [*p, t.replace("_", " ")] for t, p in PHRASES.items()}
    sessions, arrays = [], {}
    for start, end in SESSIONS:
        n = end - start + 1
        frames = np.arange(start, end + 1)
        static = np.stack([frame_image(f, 224) for f in frames])
        gripper = np.stack([frame_image(f + 1, 84) for f in frames])
        proprio = rng.uniform(-1, 1, (n, 15)).astype(np.float32)
        actions = rng.uniform(-1, 1, (n, 7)).astype(np.float32)
        stem = play / f"sessions/{start:07d}"
        write_packed(stem, static, gripper, proprio, actions)
        sessions.append({"file": f"sessions/{start:07d}", "start": start, "end": end, "frames": n})
        arrays[start] = (static, gripper, proprio, actions)
    np.savez(play / "labels.npz", start=np.array([r[0] for r in LABELS]),
             end=np.array([r[1] for r in LABELS]), task=np.array([r[2] for r in LABELS]),
             source=np.array([r[3] for r in LABELS]), lang=np.array([r[4] for r in LABELS]))
    (play / "manifest.json").write_text(json.dumps(
        {"format": "packed", "sessions": sessions, "tasks": TASKS, "invalid": INVALID}))
    (play / "global_stats.json").write_text(json.dumps(stats))
    (play / "annotations.json").write_text(json.dumps({"train": phrases, "eval": {}}))
    strings = {"", *(p for ps in phrases.values() for p in ps), *(r[4] for r in LABELS)}
    codes = write_text(root / "text", strings)
    return {"play": play, "text": root / "text", "codes": codes}


def make(data, **kw):
    options = dict(text_cache=data["text"], text_shape=TEXT_SHAPE, target="future_rgb", k=10,
                   augment=False, empty_frac=0.2)
    options.update(kw)
    return cp.CalvinFrameDataset(data["play"], **options)


def future_frame(sample):
    """The frame number encoded in the future image (a pixel of the main camera's slot)."""
    value = (sample["target_image"][0, 128, 192].item() + 1) * 127.5
    return int(round(value))


def pin(dataset, label, frame):
    dataset.plan_label = np.array([label])
    dataset.plan_frame = np.array([frame])


def test_flow_pair_shares_the_crop_without_colour_jitter(data):
    """With augmentation on, the flow pair uses the observation's crop and wrist dropout but
    no colour jitter (RAFT should see the scene's motion, not the augmentation)."""
    dataset = make(data, target="flow", augment=True, slot_dropout=0.5, empty_frac=0.0)
    for index in range(0, len(dataset), max(1, len(dataset) // 12)):
        dataset._rng = np.random.default_rng(index)
        sample = dataset[index]
        rng = np.random.default_rng(index)
        parameters = ds.sample_augmentation(rng)
        task = dataset.tasks[dataset.label_task[int(dataset.plan_label[index])]]
        rng.integers(len(dataset.phrases[task]))       # the paraphrase draw
        drop = rng.random() < 0.5
        frame = int(dataset.plan_frame[index])
        session = dataset.session_index(frame)
        static, gripper, *_ = dataset.session(session)
        t = frame - int(dataset.session_starts[session])
        plain = ds.observation_image(static[t], gripper[t], dict(parameters, colour=None), drop_wrist=drop)
        jittered = ds.observation_image(static[t], gripper[t], parameters, drop_wrist=drop)
        assert sample["flow_pair"].shape == (2, 256, 512, 3) and sample["flow_pair"].dtype == torch.uint8
        assert np.array_equal(sample["flow_pair"][0].numpy(), plain)
        assert torch.equal(sample["video"][:, 0], ds.to_model_range(jittered))
        assert "target_image" not in sample


def test_future_stops_at_the_segment_end(data):
    dataset = make(data, k=25)
    for label, (start, end, *_ ) in enumerate(LABELS):
        for frame in range(start, end):
            if not dataset.covering(frame).size or label not in dataset.covering(frame):
                continue
            if any(frame <= f <= frame + 25 for f in INVALID):
                continue
            pin(dataset, label, frame)
            assert future_frame(dataset[0]) == min(frame + 25, end) % 251
    # unlabelled anchors run to the session end
    for frame in dataset.free_frame:
        pin(dataset, -1, int(frame))
        session_end = next(e for s, e in SESSIONS if s <= frame <= e)
        sample = dataset[0]
        assert future_frame(sample) == min(int(frame) + 25, session_end) % 251
        assert float(sample["text_hidden_states"][0, 0]) == data["codes"][""]


def test_anchors(data):
    dataset = make(data)
    reach = max(dataset.k, dataset.action_horizon - 1)
    anchors = set(dataset.pair_frame.tolist()) | set(dataset.free_frame.tolist())
    for frame in anchors:
        assert not any(frame <= f <= frame + reach for f in INVALID)
        start, end = next((s, e) for s, e in SESSIONS if s <= frame <= e)
        assert frame < end
    covered = {f for s, e, *_ in LABELS for f in range(s, e)}
    assert not covered & set(dataset.free_frame.tolist())
    # an anchor is free exactly when no label covers it
    for frame in dataset.free_frame:
        assert dataset.covering(int(frame)).size == 0
    # official-only: the oracle windows' frames become unlabelled
    official = make(data, labels="official")
    assert len(official.label_start) == 3
    assert 240 in set(official.free_frame.tolist()) and 240 not in set(dataset.free_frame.tolist())


def test_pairs_plan(data):
    """`pairs` holds each (label, anchor) pair once -- the window recipe's distribution --
    plus unlabelled anchors making up `empty_frac` of the epoch."""
    dataset = make(data, empty_frac=0.2)
    labelled = dataset.plan_label >= 0
    assert sorted(zip(dataset.plan_label[labelled], dataset.plan_frame[labelled])) == \
        sorted(zip(dataset.pair_label, dataset.pair_frame))
    assert (~labelled).mean() == pytest.approx(0.2, abs=0.01)
    assert set(dataset.plan_frame[~labelled].tolist()) <= set(dataset.free_frame.tolist())
    none = make(data, empty_frac=0.0)
    assert len(none) == len(none.pair_frame) and (none.plan_label >= 0).all()


def test_balanced_plan(data):
    dataset = make(data, sampling="balanced", samples_per_epoch=20000, empty_frac=0.2)
    assert len(dataset) == 20000
    empty = dataset.plan_label == -1
    assert empty.mean() == pytest.approx(0.2, abs=1e-3)
    tasks = dataset.label_task[dataset.plan_label[~empty]]
    shares = np.bincount(tasks, minlength=3) / len(tasks)
    assert np.allclose(shares, 1 / 3, atol=0.02)
    # every planned pair is a real (label, anchor) pair
    pairs = set(zip(dataset.pair_label.tolist(), dataset.pair_frame.tolist()))
    assert all((label, f) in pairs
               for label, f in zip(dataset.plan_label[~empty], dataset.plan_frame[~empty]))
    assert set(dataset.plan_frame[empty].tolist()) <= set(dataset.free_frame.tolist())
    again = make(data, sampling="balanced", samples_per_epoch=20000, empty_frac=0.2)
    assert np.array_equal(again.plan_frame, dataset.plan_frame)  # same on every rank


def test_frame_sampling_and_text(data):
    dataset = make(data, sampling="frame", paraphrase=False)
    assert len(dataset) == len(set(dataset.all_frame.tolist()))
    dataset._rng = np.random.default_rng(0)
    seen = {}
    for index in range(len(dataset)):
        frame = int(dataset.plan_frame[index])
        sample = dataset[index]
        label = int(sample["play_label"])
        code = float(sample["text_hidden_states"][0, 0])
        if label < 0:
            assert dataset.covering(frame).size == 0 and code == data["codes"][""]
        else:
            assert label in dataset.covering(frame)
            seen.setdefault(frame, set()).add(label)
            expected = LABELS[label][4] or PHRASES[TASKS[LABELS[label][2]]][0]
            assert code == data["codes"][expected]
    # overlap 150..159 is shared by labels 0 and 1: both get drawn over the overlap
    assert set().union(*(seen[f] for f in range(150, 160))) == {0, 1}


def test_text_drop(data):
    dataset = make(data, text_drop=1.0)
    pin(dataset, 0, 120)
    assert float(dataset[0]["text_hidden_states"][0, 0]) == data["codes"][""]




def test_packed_frames_decode_and_slice(data):
    record = json.loads((data["play"] / "manifest.json").read_text())["sessions"][0]
    frames, proprio, actions = packed.open_session(data["play"], record)
    static = frames["static"]
    assert len(static) == record["frames"] and static.shape == (record["frames"], 224, 224, 3)
    assert int(static[5][0, 0, 0]) == (record["start"] + 5) % 251
    view = static[10:20]
    assert len(view) == 10 and int(view[0][0, 0, 0]) == (record["start"] + 10) % 251
    assert int(frames["gripper"][-1][0, 0, 0]) == (record["end"] + 1) % 251
    assert frames["depth_static"][0].dtype == np.float32
    assert proprio.shape == (record["frames"], 15) and actions.shape == (record["frames"], 7)


def test_play_rejects_array_format(data, tmp_path):
    manifest = json.loads((data["play"] / "manifest.json").read_text())
    manifest.pop("format")
    for name in ("labels.npz", "global_stats.json", "annotations.json"):
        (tmp_path / name).write_bytes((data["play"] / name).read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="packed"):
        make(dict(data, play=tmp_path))


def test_latent_quantization_round_trip():
    from dawn.scripts.encode_latents import dequantize, quantize

    latent = np.random.default_rng(4).normal(0, 3, (150, 4, 8, 16)).astype(np.float32)
    q, lo, scale = quantize(latent)
    assert q.dtype == np.uint8 and lo.shape == scale.shape == (3, 4)
    back = dequantize(q, lo, scale, np.arange(150))
    assert np.abs(back - latent).max() <= scale.max() / 2 + 1e-5


def write_latent_cache(play, out, layout="pair", image_size=256, k=10):
    """Latents whose every value is the global frame number (observation) and its negative
    (motion), quantized as encode_latents does."""
    from dawn.scripts.encode_latents import quantize

    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((play / "manifest.json").read_text())
    for s in manifest["sessions"]:
        frames = np.arange(s["start"], s["start"] + s["frames"], dtype=np.float32)
        stem = Path(s["file"]).name
        scales = {}
        for name, sign in (("observation", 1.0), ("motion", -1.0)):
            latent = np.broadcast_to(sign * frames[:, None, None, None], (len(frames), 4, 2, 4))
            q, lo, scale = quantize(np.ascontiguousarray(latent))
            np.save(out / f"{stem}.{name}.npy", q)
            scales[f"{name}_lo"], scales[f"{name}_scale"] = lo, scale
        np.savez(out / f"{stem}.scales.npz", **scales)
    (out / "manifest.json").write_text(json.dumps(
        {"layout": layout, "image_size": image_size, "k": k, "sessions": manifest["sessions"]}))


def test_latent_cache_samples(data, tmp_path):
    write_latent_cache(data["play"], tmp_path / "latents")
    dataset = make(data, target="none", augment=True, latent_cache=tmp_path / "latents")
    assert not dataset.augment                      # the cache is of the un-augmented view
    for index in range(0, len(dataset), max(1, len(dataset) // 25)):
        sample = dataset[index]
        frame = float(sample["play_frame"])
        assert sample["observation_latent"].shape == (4, 2, 4)
        assert torch.allclose(sample["observation_latent"], torch.full((4, 2, 4), frame), atol=0.5)
        assert torch.allclose(sample["motion_latent"], torch.full((4, 2, 4), -frame), atol=0.5)
        assert "flow_pair" not in sample and "target_image" not in sample
    for name, other in (("k20", dict(k=20)), ("stack", dict(layout="stack"))):
        write_latent_cache(data["play"], tmp_path / name, **other)
        with pytest.raises(ValueError, match="latent cache"):
            make(data, target="none", latent_cache=tmp_path / name)


def validation_split(data, tmp_path):
    """A copy of the play folder with itself, official labels only, as its validation split."""
    import shutil

    play = tmp_path / "play"
    shutil.copytree(data["play"], play)
    shutil.copytree(play / "sessions", play / "validation" / "sessions")
    table = dict(np.load(play / "labels.npz"))
    keep = table["source"] == cp.OFFICIAL
    np.savez(play / "validation" / "labels.npz", **{key: value[keep] for key, value in table.items()})
    manifest = json.loads((play / "manifest.json").read_text())
    (play / "validation" / "manifest.json").write_text(json.dumps(dict(manifest, split="validation")))
    return play


def test_validation_split(data, tmp_path):
    play = validation_split(data, tmp_path)
    val = make(dict(data, play=play), split="validation", labels="official", sampling="pairs",
               empty_frac=0.0, paraphrase=False)
    train = make(dict(data, play=play), labels="official", sampling="pairs", empty_frac=0.0)
    assert len(val) == len(train) and (val.plan_frame == train.plan_frame).all()
    tasks = val.sample_tasks()
    assert None not in tasks and set(tasks) == {TASKS[r[2]] for r in LABELS if r[3] == cp.OFFICIAL}
    assert val.instruction_at(0) == val.instruction(int(val.plan_label[0]))
    torch.testing.assert_close(val[5]["action"], train[5]["action"])
    for name in ("global_stats.json", "annotations.json"):
        (play / "validation" / name).write_bytes((play / name).read_bytes())
    with pytest.raises(ValueError, match="split"):      # a validation pack is not training data
        make(dict(data, play=play / "validation"))


def test_task_balanced_validation_indices(data, tmp_path):
    from dawn.validation import validation_indices

    play = validation_split(data, tmp_path)
    val = make(dict(data, play=play), split="validation", labels="official", sampling="pairs",
               empty_frac=0.0)
    tasks = val.sample_tasks()
    present = sorted(set(tasks))
    for count in (len(present), 2 * len(present) + 1, 1):
        picked = validation_indices(val, count)
        names = [tasks[i] for i in picked]
        assert len(picked) == count and len(set(picked.tolist())) == count
        assert names[:len(present)] == present[:count]          # round-robin, sorted tasks
        per_task = [names.count(t) for t in present]
        assert max(per_task) - min(per_task) <= 1
    assert (validation_indices(val, 5) == validation_indices(val, 5)).all()   # fixed
    even = validation_indices(val, 4, balance="even")
    assert (even == np.linspace(0, len(val) - 1, 4).round().astype(int)).all()


def test_balanced_full_uses_every_pair_with_equal_tasks(data):
    """balanced_full: every labelled pair at least once per epoch, every task exactly the
    largest task's pair count, deterministic for a seed."""
    import numpy as np

    pairs = make(data, sampling="pairs", empty_frac=0.0)
    full = make(data, sampling="balanced_full", empty_frac=0.0)
    pair_task = pairs.label_task[pairs.pair_label]
    _, counts = np.unique(pair_task, return_counts=True)
    plan_task = full.label_task[full.plan_label]
    tasks, per_task = np.unique(plan_task, return_counts=True)
    assert set(per_task) == {counts.max()} and len(full) == counts.max() * len(tasks)
    used = set(zip(full.plan_frame.tolist(), full.plan_label.tolist()))
    assert used == set(zip(pairs.pair_frame.tolist(), pairs.pair_label.tolist()))
    again = make(data, sampling="balanced_full", empty_frac=0.0)
    assert np.array_equal(full.plan_frame, again.plan_frame)
    with_empty = make(data, sampling="balanced_full", empty_frac=0.2)
    assert abs((with_empty.plan_label == -1).mean() - 0.2) < 0.01
