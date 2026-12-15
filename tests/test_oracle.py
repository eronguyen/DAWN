"""dawn/data/calvin/oracle.py without the simulator: the state extraction, the window rule
(with a stand-in oracle), the merge into executions and the new-execution flags."""

import numpy as np

from dawn.data.calvin import oracle
from fake_calvin import write_raw

SESSIONS = [(0, 99), (100, 179)]
WINDOWS = [(10, 73, "open_drawer", "open the drawer")]


def test_states_reads_every_frame(tmp_path):
    frames = write_raw(tmp_path / "raw", SESSIONS, WINDOWS, unreadable=(42,))
    oracle.states(tmp_path / "raw", tmp_path / "states.npz", workers=2)
    out = np.load(tmp_path / "states.npz")
    assert out["frame_ids"].tolist() == [f for f in range(180) if f != 42]   # files present
    row = out["frame_ids"].tolist().index(7)
    assert np.allclose(out["robot_obs"][row], frames[7]["robot_obs"])
    assert np.allclose(out["scene_obs"][row], frames[7]["scene_obs"])
    assert out["bad_ids"].tolist() == []


class StandIn:
    """An oracle whose tasks complete at fixed frames: a task is found between frames a < b
    when it completes in (a, b]."""

    task_to_id = {"open_drawer": 0, "turn_on_led": 1}

    def __init__(self, completions):
        self.completions = completions      # {frame: task}

    def get_task_info(self, a, b):
        return {t for f, t in self.completions.items() if a < f <= b}

    def get_task_info_for_set(self, a, b, tasks):
        return self.get_task_info(a, b) & set(tasks)


def test_window_rule():
    s = 1000
    p = int(np.random.default_rng(s).integers(16, 32))
    infos = {f: f for f in range(s, s + 64)}           # info of frame f: f itself
    late = StandIn({s + 55: "open_drawer"})             # completes after s + 48, nothing before
    assert oracle.window_label(infos, s, late) == (s, s + 64, 0, s)        # s + 32: from s
    busy = StandIn({s + 10: "turn_on_led", s + 55: "open_drawer"})   # another task early on
    assert oracle.window_label(infos, s, busy) == (s + p, s + 64, 0, s)    # from s + p
    early = StandIn({s + 40: "open_drawer"})            # completes before s + 48: rejected
    assert oracle.window_label(infos, s, early) is None
    two = StandIn({s + 55: "open_drawer", s + 60: "turn_on_led"})   # not exactly one task
    assert oracle.window_label(infos, s, two) is None
    assert oracle.window_label({**infos, s + p: None}, s, late) == "missing"


def test_events_merge_and_flag_new(tmp_path):
    write_raw(tmp_path / "raw", SESSIONS, WINDOWS)
    hits = [(10, 74, 0, 10), (12, 74, 0, 12), (30, 90, 0, 30),       # one open_drawer execution
            (120, 184, 1, 120), (125, 184, 1, 125)]                  # one turn_on_led, no official
    np.savez(tmp_path / "oracle.npz", indx=np.array([h[:2] for h in hits]),
             task_id=np.array([h[2] for h in hits]), window_start=np.array([h[3] for h in hits]),
             task_names=np.array(["open_drawer", "turn_on_led"]))
    oracle.events(tmp_path / "raw", tmp_path / "oracle.npz", tmp_path / "events.npz")
    out = np.load(tmp_path / "events.npz")
    assert out["indx"].tolist() == [[10, 90], [120, 184]]
    assert out["task"].tolist() == ["open_drawer", "turn_on_led"] and out["is_new"].tolist() == [False, True]


def test_all_runs_the_steps_and_skips_done_ones(tmp_path, capsys):
    """`all` without the simulator: the label step's file is already there, so it is
    skipped; states and events are written."""
    write_raw(tmp_path / "raw", SESSIONS, WINDOWS)
    folder = tmp_path / "oracle_labels"
    folder.mkdir()
    np.savez(folder / "oracle_training.npz", indx=np.array([[120, 184]]), task_id=np.array([1]),
             window_start=np.array([120]), task_names=np.array(["open_drawer", "turn_on_led"]))
    args = ["all", "--raw", str(tmp_path / "raw"), "--oracle", str(folder), "--workers", "2"]
    oracle.main(args)
    out = capsys.readouterr().out
    assert "label: " in out and "exists, skipped" in out
    assert (folder / "states_training.npz").exists()
    assert np.load(folder / "events_training.npz")["is_new"].tolist() == [True]
    oracle.main(args)                                   # done: every step skipped
    assert capsys.readouterr().out.count("exists, skipped") == 3
