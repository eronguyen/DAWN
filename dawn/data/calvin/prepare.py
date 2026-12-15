"""Prepare CALVIN as play data (read by dawn/data/calvin/frame.py) from the official release: every frame of
the play sessions, packed (dawn/data/common/packed.py), labelled by the official language windows
and, for the training split, by the CALVIN task oracle's new executions.

    python -m dawn.data.calvin.prepare build --raw <CALVIN>/task_ABC_D/training \
        --oracle <CALVIN>/oracle_labels --out data/calvin_play_v2 --workers 48
    python -m dawn.data.calvin.prepare build --raw <CALVIN>/task_ABC_D/validation \
        --out data/calvin_play_v2/validation                   # official labels only
    python -m dawn.data.calvin.prepare add-abs --root data/calvin_play_v2 --raw ...

Re-running `build` skips finished sessions. Layout of --out:

    sessions/<start>.static.jpg       rgb_static 200 px, PIL JPEG quality 75 (decoded and
                                      resized to 224 px by the loader)
    sessions/<start>.gripper.jpg      rgb_gripper 84 px, JPEG quality 75
    sessions/<start>.depth_static.png depth_static 200 px, uint16 PNG in 0.1 mm units
    sessions/<start>.depth_gripper.png depth_gripper 84 px, uint16 PNG in 0.1 mm units
    sessions/<start>.npz              proprio [T,15] robot_obs, actions [T,7] rel_actions,
                                      <stream>_offsets [T+1], <stream>_kind [T], invalid
    labels.npz                        start, end (inclusive), task, source (0 official, 1 oracle), lang
    manifest.json                     "format": "packed", sessions, tasks, invalid, encodings, ...
    global_stats.json                 min/max of proprio[6:14] and of the action over the
                                      official training windows (training split only)
    annotations.json                  training phrases per task (annotations.yaml, the
                                      task name, the official instructions) and the evaluation
                                      phrase per task (evaluation/calvin/annotations.yaml)

A frame the release cannot read (3 of the 1.8 M of task_ABC_D training) is stored as its
nearest readable neighbour and listed as invalid: the loader never anchors a sample whose
reach includes it, and the statistics leave it out. Depth is never read in training.
The text cache is built afterwards by dawn/scripts/encode_text.py.
"""

import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from dawn.data.common.packed import DEPTH_SCALE, IMAGE_SIZE, RAW, STREAMS, SUFFIX
from dawn.data.calvin.frame import OFFICIAL, ORACLE
from dawn.data.calvin.oracle import safe_npy
from dawn.data.common.sample import PROPRIO_SLICE

JPEG_QUALITY = 75
TRAIN_PHRASES = Path(__file__).with_name("annotations.yaml")
EVAL_PHRASES = Path(__file__).resolve().parents[3] / "evaluation/calvin/annotations.yaml"
NEIGHBOURS = 30                   # how far an unreadable frame looks for a readable one


# ----------------------------------------------------------------------------- codecs
def encode_jpeg(image, quality=JPEG_QUALITY):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "JPEG", quality=int(quality))
    return buffer.getvalue()


def encode_png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG", compress_level=6)
    return buffer.getvalue()


def encode_depth(depth, frame):
    units = np.round(np.asarray(depth, np.float64) * DEPTH_SCALE)
    if units.min() < 0 or units.max() > 65535:
        raise ValueError(f"frame {frame}: depth {depth.min():.4f}..{depth.max():.4f} m is outside "
                         f"the uint16 range at {1 / DEPTH_SCALE * 1000:g} mm")
    return encode_png(units.astype(np.uint16))


# ----------------------------------------------------------------------------- labels
def oracle_windows(oracle_dir, tasks):
    """One window per new oracle execution: its earliest-ending detection [a, end]."""
    oracle_dir = Path(oracle_dir)
    hits = np.load(oracle_dir / "oracle_training.npz")
    events = np.load(oracle_dir / "events_training.npz")
    names = [str(t) for t in hits["task_names"]]
    hit_task = np.array([tasks.index(names[i]) for i in hits["task_id"]])
    hit_start, hit_end = hits["indx"][:, 0], hits["indx"][:, 1]
    by_task = {}
    for task in np.unique(hit_task):
        rows = np.where(hit_task == task)[0]
        rows = rows[np.argsort(hit_end[rows], kind="stable")]
        by_task[int(task)] = (rows, hit_end[rows])
    windows = []
    for (start, end), name, new in zip(events["indx"], events["task"], events["is_new"]):
        if not new:
            continue
        task = tasks.index(str(name))
        rows, ends = by_task[task]
        # hits of this task inside the execution, earliest end first
        lo, hi = np.searchsorted(ends, start, side="left"), np.searchsorted(ends, end, side="right")
        inside = [r for r in rows[lo:hi] if hit_start[r] >= start]
        if not inside:
            raise ValueError(f"No oracle hit inside execution {start}-{end} ({name})")
        row = inside[0]
        windows.append((int(hit_start[row]), int(hit_end[row]), task))
    return windows


def build_labels(raw, oracle_dir, sessions):
    """(tasks, rows): rows are (start, end inclusive, task index, source, lang)."""
    annotation = safe_npy(Path(raw) / "lang_annotations" / "auto_lang_ann.npy")
    official = np.asarray(annotation["info"]["indx"]).reshape(-1, 2)
    official_task = [str(t) for t in annotation["language"]["task"]]
    official_lang = [str(t) for t in annotation["language"]["ann"]]
    found = set()           # tasks the oracle saw but no official window has (small splits)
    if oracle_dir is not None:
        found = {str(t) for t in np.load(Path(oracle_dir) / "events_training.npz")["task"]}
    tasks = sorted(set(official_task) | found)
    rows = [(int(s), int(e), tasks.index(t), OFFICIAL, lang)
            for (s, e), t, lang in zip(official, official_task, official_lang)]
    if oracle_dir is not None:      # None: the official windows only (the validation split)
        rows += [(s, e, t, ORACLE, "") for s, e, t in oracle_windows(oracle_dir, tasks)]
    starts = np.array([s["start"] for s in sessions])
    ends = np.array([s["end"] for s in sessions])
    for s, e, *_ in rows:
        i = np.searchsorted(starts, s, side="right") - 1
        if i < 0 or e > ends[i]:
            raise ValueError(f"Label {s}-{e} crosses a session boundary")
    return tasks, rows


# ----------------------------------------------------------------------------- build
def _read_raw(raw, frame):
    keys = ("rgb_static", "rgb_gripper", "robot_obs", "rel_actions", "depth_static", "depth_gripper")
    try:
        with zipfile.ZipFile(Path(raw) / f"episode_{frame:07d}.npz") as archive:
            values = {}
            for key in keys:
                with archive.open(key + ".npy") as f:
                    values[key] = np.lib.format.read_array(f, allow_pickle=False)
            return values
    except Exception:
        return None


def _encode_chunk(job):
    """Encode frames [a, b] of one session (CPU worker)."""
    raw, session, a, b, quality = job
    out = {stream: [] for stream in STREAMS}
    proprio, actions, invalid = [], [], []
    for frame in range(a, b + 1):
        values = _read_raw(raw, frame)
        if values is None:
            for step in [s for d in range(1, NEIGHBOURS) for s in (-d, d)]:
                values = _read_raw(raw, frame + step)
                if values is not None:
                    break
            else:
                raise ValueError(f"frame {frame}: no readable frame within {NEIGHBOURS}")
            invalid.append(frame)
        out["static"].append(encode_jpeg(values["rgb_static"], quality))
        out["gripper"].append(encode_jpeg(values["rgb_gripper"], quality))
        out["depth_static"].append(encode_depth(values["depth_static"], frame))
        out["depth_gripper"].append(encode_depth(values["depth_gripper"], frame))
        proprio.append(values["robot_obs"])
        actions.append(values["rel_actions"])
    return {"session": session, "a": a, "b": b, "bytes": out, "invalid": invalid,
            "proprio": np.asarray(proprio, np.float32), "actions": np.asarray(actions, np.float32)}


class _SessionWriter:
    def __init__(self, output, record):
        self.stem = Path(output) / record["file"]
        self.record = record
        self.files = {s: open(f"{self.stem}.{SUFFIX[s]}.partial", "wb") for s in STREAMS}
        self.offsets = {s: [0] for s in STREAMS}
        self.proprio, self.actions, self.invalid = [], [], []
        self.next = record["start"]

    def add(self, chunk):
        if chunk["a"] != self.next:
            raise RuntimeError(f"chunk {chunk['a']} out of order (expected {self.next})")
        for stream in STREAMS:
            for data in chunk["bytes"][stream]:
                self.files[stream].write(data)
                self.offsets[stream].append(self.offsets[stream][-1] + len(data))
        self.proprio.append(chunk["proprio"])
        self.actions.append(chunk["actions"])
        self.invalid += chunk["invalid"]
        self.next = chunk["b"] + 1

    def done(self):
        return self.next > self.record["end"]

    def finish(self):
        for f in self.files.values():
            f.close()
        frames = self.record["frames"]
        arrays = {f"{s}_offsets": np.asarray(self.offsets[s], np.int64) for s in STREAMS}
        arrays.update({f"{s}_kind": np.full(frames, RAW, np.uint8) for s in ("static", "gripper")})
        arrays.update(proprio=np.concatenate(self.proprio), actions=np.concatenate(self.actions),
                      invalid=np.asarray(self.invalid, np.int64))
        if len(arrays["proprio"]) != frames:
            raise RuntimeError(f"{self.stem}: {len(arrays['proprio'])} frames written")
        for stream in STREAMS:
            os.replace(f"{self.stem}.{SUFFIX[stream]}.partial", f"{self.stem}.{SUFFIX[stream]}")
        temporary = f"{self.stem}.partial.npz"
        np.savez(temporary, **arrays)
        os.replace(temporary, f"{self.stem}.npz")   # written last: marks the session complete
        return self.invalid


def statistics(output, sessions, rows, invalid):
    """Mean / std / min / max of proprio[6:14] and of the action over the official windows'
    readable frames (the loader normalizes with min / max)."""
    starts = np.array([s["start"] for s in sessions])
    bad = set(invalid)
    spans = {}
    for start, end, _, source, _ in rows:
        if source == OFFICIAL:
            spans.setdefault(int(np.searchsorted(starts, start, side="right") - 1), []).append((start, end))
    proprio, actions = [], []
    for index, windows in sorted(spans.items()):
        record = sessions[index]
        with np.load(Path(output) / f"{record['file']}.npz") as meta:
            p, a = meta["proprio"], meta["actions"]
        for start, end in windows:
            frames = np.array([f for f in range(start, end + 1) if f not in bad]) - record["start"]
            proprio.append(p[frames][:, PROPRIO_SLICE].astype(np.float64))
            actions.append(a[frames].astype(np.float64))
    stats = {}
    for key, value in (("proprio", np.concatenate(proprio)), ("actions", np.concatenate(actions))):
        stats[key] = {"mean": value.mean(0).tolist(), "std": value.std(0).tolist(),
                      "min": value.min(0).tolist(), "max": value.max(0).tolist()}
    stats["normalization"] = "minmax"
    stats["proprio_indices"] = list(range(PROPRIO_SLICE.start, PROPRIO_SLICE.stop))
    return stats


def annotations(tasks, rows):
    """Training phrases per task (annotations.yaml, the task name, then the official
    instructions in window order) and the evaluation phrase per task."""
    train = yaml.safe_load(TRAIN_PHRASES.read_text())
    train = {task: [*phrases, task.replace("_", " ")] for task, phrases in train.items()}
    for _, _, task, source, lang in rows:
        if source == OFFICIAL:
            phrases = train.setdefault(tasks[task], [])
            if lang not in phrases:
                phrases.append(lang)
    evaluation = {task: phrases[0] for task, phrases in yaml.safe_load(EVAL_PHRASES.read_text()).items()}
    return {"train": train, "eval": evaluation}


def write_json(path, value):
    temporary = Path(f"{path}.partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def build(raw, oracle_dir, output, workers, quality=JPEG_QUALITY, chunk=256, limit_sessions=0):
    from concurrent.futures import ProcessPoolExecutor

    raw, output = Path(raw), Path(output)
    split = raw.name if raw.name in ("training", "validation") else "training"
    (output / "sessions").mkdir(parents=True, exist_ok=True)
    bounds = np.asarray(safe_npy(raw / "ep_start_end_ids.npy")).reshape(-1, 2)
    sessions = [{"file": f"sessions/{int(s):07d}", "start": int(s), "end": int(e),
                 "frames": int(e - s + 1)} for s, e in sorted(bounds.tolist())]
    tasks, rows = build_labels(raw, oracle_dir, sessions)
    if limit_sessions:                 # smoke runs: the first sessions and their labels
        sessions = sessions[:limit_sessions]
        rows = [r for r in rows if r[1] <= sessions[-1]["end"]]
    pending = [s for s in sessions if not (output / f"{s['file']}.npz").exists()]
    jobs = [(str(raw), i, a, min(a + chunk - 1, s["end"]), quality)
            for i, s in enumerate(pending) for a in range(s["start"], s["end"] + 1, chunk)]
    print(f"BUILD {len(pending)}/{len(sessions)} sessions to encode, {len(jobs)} chunks", flush=True)
    writer, written = None, 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, result in enumerate(pool.map(_encode_chunk, jobs, chunksize=1), 1):
            if writer is None:
                writer = _SessionWriter(output, pending[result["session"]])
            writer.add(result)
            if writer.done():
                invalid = writer.finish()
                written += 1
                note = f" invalid {invalid}" if invalid else ""
                print(f"SESSION {writer.record['start']} ({written}/{len(pending)}){note}", flush=True)
                writer = None
            if done % 200 == 0:
                print(f"CHUNKS {done}/{len(jobs)}", flush=True)
    starts, ends, task, source = (np.array([r[i] for r in rows], np.int64) for i in range(4))
    np.savez(output / "labels.npz", start=starts, end=ends, task=task, source=source,
             lang=np.array([r[4] for r in rows]))
    invalid, size = [], 0
    for s in sessions:
        with np.load(output / f"{s['file']}.npz") as meta:
            invalid += meta["invalid"].tolist()
        size += sum(os.path.getsize(output / f"{s['file']}.{SUFFIX[x]}") for x in STREAMS)
    invalid = sorted(invalid)
    if split == "training":            # a held-out split is normalized with these
        write_json(output / "global_stats.json", statistics(output, sessions, rows, invalid))
        write_json(output / "annotations.json", annotations(tasks, rows))
    manifest = {
        "format": "packed", "dataset": "calvin", "split": split, "sessions": sessions,
        "tasks": tasks, "invalid": invalid, "frames": sum(s["frames"] for s in sessions),
        "labels": {"official": int((source == OFFICIAL).sum()), "oracle": int((source == ORACLE).sum())},
        "encoding": {"static": f"PIL JPEG q{quality} of the 200 px frame, PIL bilinear to 224 at load",
                     "gripper": f"PIL JPEG q{quality}, 84 px", "depth": f"uint16 PNG, metres x {DEPTH_SCALE:g}",
                     "invalid": "unreadable in the release: the nearest readable frame, never anchored"},
        "jpeg_quality": int(quality), "depth_scale": DEPTH_SCALE, "bytes": int(size),
        "source": {"raw": str(raw), "oracle": str(oracle_dir)},
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE, 3], "state_dim": 8, "action_dim": 7,
    }
    write_json(output / "manifest.json", manifest)
    print(f"Packed {len(sessions)} sessions, {manifest['frames']} frames, {size / 2**30:.1f} GiB; "
          f"invalid {invalid}", flush=True)
    return manifest


def _read_abs(job):
    """CALVIN `actions` (absolute: tcp pos 3, euler 3, gripper -1/1) of frames [a, b]; a frame
    unreadable in `raw` is read from `fallback` (dir, frame offset), e.g. the same recording
    in another CALVIN release."""
    raw, a, b, fallback = job
    out = np.zeros((b - a + 1, 7), np.float32)
    for k, frame in enumerate(range(a, b + 1)):
        sources = [(raw, frame)] + ([(fallback[0], frame + fallback[1])] if fallback else [])
        for folder, i in sources:
            try:
                with zipfile.ZipFile(Path(folder) / f"episode_{i:07d}.npz") as archive:
                    with archive.open("actions.npy") as f:
                        out[k] = np.lib.format.read_array(f, allow_pickle=False)
                break
            except Exception:
                continue
        else:
            raise ValueError(f"frame {frame}: no readable absolute action")
    return a, out


def add_abs_actions(root, raw, workers, fallback=None, chunk=2000):
    """Add `abs_actions` [T, 7] (CALVIN's absolute `actions`) to every session npz of a
    packed play folder. Checks each against the next frame's state, which it should equal:
    abs_actions[t] ~ (proprio[t+1][:6], proprio[t+1][14])."""
    from concurrent.futures import ProcessPoolExecutor

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    pending = []
    for s in manifest["sessions"]:
        with np.load(root / f"{s['file']}.npz") as meta:
            if "abs_actions" not in meta.files:
                pending.append(s)
    jobs = [(str(raw), a, min(a + chunk - 1, s["end"]), fallback)
            for s in pending for a in range(s["start"], s["end"] + 1, chunk)]
    print(f"ABS {len(pending)}/{len(manifest['sessions'])} sessions, {len(jobs)} chunks", flush=True)
    values = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (a, out) in enumerate(pool.map(_read_abs, jobs, chunksize=1), 1):
            values[a] = out
            if done % 200 == 0:
                print(f"ABS chunks {done}/{len(jobs)}", flush=True)
    pos_err, exact, grip = [], 0, 0
    for s in pending:
        abs_actions = np.concatenate([values[a] for a in range(s["start"], s["end"] + 1, chunk)])
        assert abs_actions.shape == (s["frames"], 7) and np.isfinite(abs_actions).all()
        stem = root / s["file"]
        with np.load(f"{stem}.npz") as meta:
            arrays = {key: meta[key] for key in meta.files}
        nxt = arrays["proprio"][1:]
        err = np.abs(abs_actions[:-1, :3] - nxt[:, :3]).max(1)
        pos_err.append(err)
        exact += int((err < 1e-6).sum())
        grip += int((abs_actions[:-1, 6] == nxt[:, 14]).sum())
        arrays["abs_actions"] = abs_actions
        temporary = f"{stem}.partial.npz"
        np.savez(temporary, **arrays)
        os.replace(temporary, f"{stem}.npz")
    if pending:
        pos_err = np.concatenate(pos_err)
        print(f"ABS check vs next-frame state: position exact {exact / len(pos_err):.1%}, "
              f"max error {pos_err.max() * 1000:.2f} mm, gripper equal {grip / len(pos_err):.1%}",
              flush=True)
    manifest["abs_actions"] = ("abs_actions [T,7]: CALVIN actions (absolute tcp position 3, "
                               "euler 3, gripper -1/1); ~ next frame's proprio[:6], proprio[14]")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--raw", type=Path, required=True, help="<CALVIN>/task_*/training or validation")
    make.add_argument("--oracle", type=Path, default=None, help="omit: official labels only")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--workers", type=int, default=32)
    make.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY)
    make.add_argument("--limit-sessions", type=int, default=0, help="smoke runs")
    absolute = commands.add_parser("add-abs", help="add abs_actions to a packed play folder")
    absolute.add_argument("--root", type=Path, required=True)
    absolute.add_argument("--raw", type=Path, required=True)
    absolute.add_argument("--fallback", type=Path, default=None,
                          help="another release holding the same frames (for unreadable ones)")
    absolute.add_argument("--fallback-offset", type=int, default=0)
    absolute.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.command == "add-abs":
        fallback = None if args.fallback is None else (str(args.fallback), args.fallback_offset)
        return add_abs_actions(args.root, args.raw, args.workers, fallback)
    build(args.raw, args.oracle, args.out, args.workers, args.jpeg_quality,
          limit_sessions=args.limit_sessions)


if __name__ == "__main__":
    main()
