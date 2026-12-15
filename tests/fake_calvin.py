"""A tiny raw CALVIN release (the official layout dawn/data/calvin/prepare.py reads):
episode_<frame>.npz per frame, ep_start_end_ids.npy, lang_annotations/auto_lang_ann.npy and,
optionally, oracle labels. Static pixels encode the frame number."""

import numpy as np


def write_raw(folder, sessions, windows, unreadable=(), seed=0):
    """sessions: [(start, end)]; windows: [(start, end, task, instruction)] (inclusive);
    unreadable: frames whose file is left out. -> {frame: the arrays written}."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for start, end in sessions:
        for frame in range(start, end + 1):
            values = {
                "rgb_static": np.full((200, 200, 3), frame % 251, np.uint8),
                "rgb_gripper": rng.integers(0, 256, (84, 84, 3), dtype=np.uint8),
                "robot_obs": rng.uniform(-1, 1, 15).astype(np.float32),
                "rel_actions": rng.uniform(-1, 1, 7).astype(np.float32),
                "actions": rng.uniform(-1, 1, 7).astype(np.float32),
                "depth_static": rng.uniform(0, 5, (200, 200)).astype(np.float32),
                "depth_gripper": rng.uniform(0, 2, (84, 84)).astype(np.float32),
            }
            values["scene_obs"] = rng.uniform(-1, 1, 24)   # last: the other draws keep their values
            frames[frame] = values
            if frame not in unreadable:
                np.savez(folder / f"episode_{frame:07d}.npz", **values)
    np.save(folder / "ep_start_end_ids.npy", np.array(sessions, np.int64))
    (folder / "lang_annotations").mkdir(exist_ok=True)
    np.save(folder / "lang_annotations" / "auto_lang_ann.npy", {
        "info": {"indx": [(s, e) for s, e, _, _ in windows]},
        "language": {"ann": [lang for *_, lang in windows], "task": [task for _, _, task, _ in windows]},
    }, allow_pickle=True)
    return frames


def write_oracle(folder, executions):
    """executions: [(start, end, task, is_new)], each with one oracle detection = itself."""
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted({task for _, _, task, _ in executions})
    np.savez(folder / "oracle_training.npz", task_names=np.array(names),
             task_id=np.array([names.index(t) for _, _, t, _ in executions]),
             indx=np.array([(s, e) for s, e, _, _ in executions]))
    np.savez(folder / "events_training.npz", indx=np.array([(s, e) for s, e, _, _ in executions]),
             task=np.array([t for _, _, t, _ in executions]),
             is_new=np.array([new for *_, new in executions]))
    return folder
