"""dawn/data/calvin/prepare.py on a tiny raw CALVIN release: sessions, labels (official +
oracle), an unreadable frame, the statistics and annotations, the validation split, and the
play dataset reading the result."""

import json

import numpy as np
import pytest
import yaml

from fake_calvin import write_oracle, write_raw
from dawn.data.common.packed import open_session
from dawn.data.calvin.frame import OFFICIAL, ORACLE, CalvinFrameDataset
from dawn.scripts.encode_text import collect_instructions
from dawn.data.calvin.prepare import EVAL_PHRASES, build

SESSIONS = [(0, 59), (60, 129)]
WINDOWS = [(5, 30, "open_drawer", "pull the drawer open"),
           (70, 100, "turn_on_led", "switch on the light"),
           (102, 125, "open_drawer", "open the drawer")]
ORACLE_RUNS = [(32, 50, "turn_on_led", True), (8, 25, "open_drawer", False)]
UNREADABLE = [20]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("calvin")
    frames = write_raw(root / "raw" / "training", SESSIONS, WINDOWS, UNREADABLE)
    write_raw(root / "raw" / "validation", [(0, 39)], [(3, 20, "turn_on_led", "turn on the led")], seed=1)
    oracle = write_oracle(root / "oracle", ORACLE_RUNS)
    out = root / "calvin_play"
    build(root / "raw" / "training", oracle, out, workers=2)
    build(root / "raw" / "validation", None, out / "validation", workers=1)
    return {"out": out, "frames": frames, "root": root}


def test_sessions_labels_and_the_unreadable_frame(prepared):
    out, frames = prepared["out"], prepared["frames"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["format"] == "packed" and manifest["split"] == "training"
    assert [(s["start"], s["end"]) for s in manifest["sessions"]] == SESSIONS
    assert manifest["invalid"] == UNREADABLE and manifest["frames"] == 130
    assert manifest["tasks"] == ["open_drawer", "turn_on_led"]
    labels = np.load(out / "labels.npz")
    rows = list(zip(labels["start"].tolist(), labels["end"].tolist(), labels["task"].tolist(),
                    labels["source"].tolist(), labels["lang"].tolist()))
    official = [(s, e, manifest["tasks"].index(t), OFFICIAL, lang) for s, e, t, lang in WINDOWS]
    assert rows == official + [(32, 50, 1, ORACLE, "")]          # only the new execution
    record = manifest["sessions"][0]
    streams, proprio, actions = open_session(out, record)
    assert np.array_equal(proprio[33], frames[33]["robot_obs"])
    assert np.array_equal(actions[33], frames[33]["rel_actions"])
    # the unreadable frame holds its nearest readable neighbour's (the frame before)
    assert np.array_equal(proprio[20], frames[19]["robot_obs"])
    assert abs(int(streams["static"][20][100, 100, 0]) - 19) <= 2      # JPEG of a flat image
    assert streams["static"][33].shape == (224, 224, 3)


def test_statistics_and_annotations(prepared):
    out, frames = prepared["out"], prepared["frames"]
    stats = json.loads((out / "global_stats.json").read_text())
    used = [f for s, e, *_ in WINDOWS for f in range(s, e + 1) if f not in UNREADABLE]
    proprio = np.stack([frames[f]["robot_obs"][6:14] for f in used]).astype(np.float64)
    actions = np.stack([frames[f]["rel_actions"] for f in used]).astype(np.float64)
    assert np.array_equal(stats["proprio"]["min"], proprio.min(0)) and np.array_equal(stats["actions"]["max"], actions.max(0))
    assert stats["normalization"] == "minmax" and stats["proprio_indices"] == list(range(6, 14))
    annotations = json.loads((out / "annotations.json").read_text())
    drawer = annotations["train"]["open_drawer"]
    assert drawer[-2:] == ["open drawer", "pull the drawer open"]      # task name, new instruction
    assert drawer.count("open the drawer") == 1                         # already a phrase
    assert len(annotations["train"]) == 34 and len(annotations["eval"]) == 34
    assert annotations["eval"]["open_drawer"] == yaml.safe_load(EVAL_PHRASES.read_text())["open_drawer"][0]
    validation = json.loads((out / "validation" / "manifest.json").read_text())
    assert validation["split"] == "validation" and validation["invalid"] == []
    assert not (out / "validation" / "global_stats.json").exists()   # the training split's are used
    strings = collect_instructions(out)
    assert {"", "switch on the light", "turn on the led", annotations["eval"]["turn_on_led"]} <= set(strings)


def test_frame_dataset_reads_it(prepared, tmp_path):
    out = prepared["out"]
    from fake_text import write_cache
    cache = write_cache(tmp_path / "text", collect_instructions(out), shape=(4, 8))
    data = CalvinFrameDataset(out, text_cache=cache, text_shape=(4, 8), target="future_rgb", k=10,
                       augment=False, empty_frac=0.2)
    reach = 10
    assert not np.any((data.all_frame <= 20) & (data.all_frame + reach >= 20))   # never anchored
    assert {int(f) for f in data.pair_frame} >= {32, 70, 102}
    sample = data[0]
    assert sample["video"].shape == (3, 1, 256, 512) and sample["action"].shape == (10, 7)
    val = CalvinFrameDataset(out, text_cache=cache, text_shape=(4, 8), split="validation", labels="official",
                      sampling="pairs", empty_frac=0.0, augment=False, target="flow")
    assert len(val) == 20 - 3 and val.sample_tasks()[0] == "turn_on_led"


def test_rebuild_skips_finished_sessions(prepared, capsys):
    build(prepared["root"] / "raw" / "training", prepared["root"] / "oracle", prepared["out"], workers=1)
    assert "BUILD 0/2 sessions" in capsys.readouterr().out


def test_an_oracle_task_without_official_windows(tmp_path):
    # a small split: the oracle finds a task no official window has (it was a crash)
    write_raw(tmp_path / "raw", SESSIONS, WINDOWS, [])
    oracle = write_oracle(tmp_path / "oracle", ORACLE_RUNS + [(80, 95, "lift_red_block_table", True)])
    build(tmp_path / "raw", oracle, tmp_path / "out", workers=1)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["tasks"] == ["lift_red_block_table", "open_drawer", "turn_on_led"]
    assert manifest["labels"] == {"official": 3, "oracle": 2}
