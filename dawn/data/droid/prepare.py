"""DROID (RLDS tfrecord shards) -> the packed play layout of `dawn/data/common/packed.py`.

Standalone: numpy only. The tfrecord framing and the protobuf wire format of `Example` are
read here, so no TensorFlow / tfds and no other repository is needed. The output folder holds
everything a loader needs; the shards are read once.

    python -m dawn.data.droid.prepare build --shards <droid/1.0.1> --episodes <list.json> \
        --keep-ranges <keep_ranges_1_0_1.json> --out <out> --workers 32
    python -m dawn.data.droid.prepare build --out <out>     # rebuild from <out>/source

Layout of --out (as calvin_play_v2):

    sessions/<start>.static.jpg         exterior_image_1_left, the shard's JPEG bytes (320x180)
    sessions/<start>.gripper.jpg        wrist_image_left, the shard's JPEG bytes (320x180)
    sessions/<start>.depth_*.png        empty (DROID RLDS has no depth; the loader wants the streams)
    sessions/<start>.npz                proprio [T,15], actions [T,7], abs_actions [T,7],
                                        orig_step [T], <stream>_offsets [T+1], static_kind /
                                        gripper_kind [T] = 1 (the loader then keeps the frame's
                                        own size instead of resizing it to a square)
    manifest.json, labels.npz, global_stats.json, annotations.json, text_strings.json
    source/episodes.json, source/keep_ranges.json, source/prepare.py

One session per episode: the frames kept by the filter, in order, back to back.
    proprio   [0:6] cartesian_position, [6] gripper_position, [7:14] joint_position,
              [14] gripper_position   (CALVIN robot_obs layout: the loader takes [6:14])
    actions   action_dict/cartesian_velocity (6) + action_dict/gripper_position (1)
    abs_actions  action_dict/cartesian_position (6) + action_dict/gripper_position (1)
Filter: a step is kept when it lies in one of the episode's keep ranges [start, end) (DROID's
idle filter) and its action is significant: a cartesian_velocity component above
--min-velocity, or the gripper command changing / the gripper moving by more than --min-gripper.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

STREAMS = ("static", "gripper", "depth_static", "depth_gripper")
SUFFIX = {"static": "static.jpg", "gripper": "gripper.jpg",
          "depth_static": "depth_static.png", "depth_gripper": "depth_gripper.png"}
CAMERAS = {"static": "steps/observation/exterior_image_1_left",
           "gripper": "steps/observation/wrist_image_left"}
LANGUAGE = ("steps/language_instruction", "steps/language_instruction_2",
            "steps/language_instruction_3")
FOLDER, FILE = "episode_metadata/recording_folderpath", "episode_metadata/file_path"
FLOATS = {"steps/observation/cartesian_position": 6, "steps/observation/gripper_position": 1,
          "steps/observation/joint_position": 7, "steps/action_dict/cartesian_velocity": 6,
          "steps/action_dict/cartesian_position": 6, "steps/action_dict/gripper_position": 1}
FPS = 15


# ----------------------------------------------------------------------------- tfrecord / protobuf
def varint(buffer, position):
    result, shift = 0, 0
    while True:
        byte = buffer[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, position
        shift += 7


def fields(buffer, start, end):
    """(field number, wire type, value start, value end, next) of a message's fields; a
    field reaching past `end` stops the walk (a truncated buffer)."""
    position = start
    while position < end:
        try:
            tag, cursor = varint(buffer, position)
            number, wire = tag >> 3, tag & 7
            if wire == 2:
                length, cursor = varint(buffer, cursor)
                stop = cursor + length
            elif wire == 0:
                _, stop = varint(buffer, cursor)
            elif wire == 5:
                stop = cursor + 4
            elif wire == 1:
                stop = cursor + 8
            else:
                raise ValueError(f"wire type {wire}")
        except IndexError:
            return
        if stop > end:
            return
        yield number, wire, cursor, stop
        position = stop


def features(buffer, wanted=None, limit=None):
    """{name: (start, end) of its Feature message} of a serialised Example. `limit`: the
    buffer holds only that many bytes of the record (entries past it are not returned)."""
    size = len(buffer) if limit is None else limit
    found = {}
    for number, wire, a, b in fields(buffer, 0, size):
        if number != 1 or wire != 2:           # Example.features
            continue
        for number, wire, a, b in fields(buffer, a, min(b, size)):
            if number != 1 or wire != 2:       # Features.feature (map entry)
                continue
            name, value = None, None
            for number, wire, c, d in fields(buffer, a, b):
                if number == 1:
                    name = bytes(buffer[c:d]).decode()
                elif number == 2:
                    value = (c, d)
            if name is not None and value is not None and (wanted is None or name in wanted):
                found[name] = value
    return found


def bytes_list(buffer, span):
    out = []
    for number, wire, a, b in fields(buffer, *span):
        if number == 1 and wire == 2:          # Feature.bytes_list
            out += [(c, d) for n, w, c, d in fields(buffer, a, b) if n == 1 and w == 2]
    return out


def float_list(buffer, span):
    parts = []
    for number, wire, a, b in fields(buffer, *span):
        if number == 2 and wire == 2:          # Feature.float_list
            for n, w, c, d in fields(buffer, a, b):
                if n == 1:                     # packed (wire 2) or a single float (wire 5)
                    parts.append(np.frombuffer(buffer, "<f4", (d - c) // 4, c))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def record_key(fd, start, length):
    """Episode key of the record at [start, start + length), reading only the headers of its
    features (their order differs per record; the image features are megabytes and skipped)."""
    head = os.pread(fd, 16, start)
    if head[0] != 0x0A:
        raise ValueError("record does not start with Example.features")
    size, cursor = varint(head, 1)
    position, end = start + cursor, start + cursor + size
    if end != start + length:
        raise ValueError("Example.features does not span the record")
    found = {}
    while position < end and len(found) < 2:
        chunk = os.pread(fd, 256, position)
        if chunk[0] != 0x0A:
            raise ValueError("unexpected field in Features")
        size, cursor = varint(chunk, 1)
        entry_end = position + cursor + size
        if chunk[cursor] != 0x0A:
            raise ValueError("map entry does not start with its key")
        key_size, cursor = varint(chunk, cursor + 1)
        name = chunk[cursor:cursor + key_size].decode()
        if name in (FOLDER, FILE):
            entry = memoryview(os.pread(fd, entry_end - position, position))
            span = features(b"\x0a" + _varint(len(entry)) + bytes(entry), (name,))
            wrapped = memoryview(b"\x0a" + _varint(len(entry)) + bytes(entry))
            found[name] = bytes(wrapped[slice(*bytes_list(wrapped, span[name])[0])]).decode()
        position = entry_end
    return f"{found[FOLDER]}--{found[FILE]}"


def _varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def records(path, want):
    """Serialised Examples of a tfrecord file for which `want(key)` is true, as (index, key,
    memoryview). Of the other records only the feature headers are read."""
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):       # no readahead: most of the file is skipped
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        size, position, index = os.fstat(fd).st_size, 0, 0
        while position + 12 <= size:
            length = struct.unpack("<Q", os.pread(fd, 8, position))[0]
            start = position + 12
            key = record_key(fd, start, length)
            if want(key):
                data = bytearray()
                while len(data) < length:
                    part = os.pread(fd, min(length - len(data), 1 << 24), start + len(data))
                    if not part:
                        raise ValueError(f"{path}: truncated record {index}")
                    data += part
                yield index, key, memoryview(bytes(data))
            position = start + length + 4
            index += 1
    finally:
        os.close(fd)


# ----------------------------------------------------------------------------- one shard
def keep_mask(steps, ranges, velocity, gripper_command, gripper_state, min_velocity, min_gripper):
    """(in a keep range, and with a significant action) per step."""
    inside = np.zeros(steps, bool)
    for start, end in ranges:
        inside[int(start):int(end)] = True
    moving = np.abs(velocity).max(axis=1) > min_velocity
    command = np.abs(np.diff(gripper_command, prepend=gripper_command[:1])) > min_gripper
    motion = np.abs(np.diff(gripper_state, append=gripper_state[-1:])) > min_gripper
    return inside, inside & (moving | command | motion)


def convert_shard(job):
    shard, output, ranges, min_velocity, min_gripper, min_frames = job
    folder = Path(output) / "sessions" / "_parts"
    done = folder / f"{Path(shard).name}.json"
    if done.exists():
        return json.loads(done.read_text())
    rows = []
    for index, key, record in records(shard, ranges.__contains__):
        spans = features(record)
        steps = len(bytes_list(record, spans[LANGUAGE[0]]))
        values = {name: float_list(record, spans[name]).reshape(steps, width).astype(np.float32)
                  for name, width in FLOATS.items()}
        velocity = values["steps/action_dict/cartesian_velocity"]
        command = values["steps/action_dict/gripper_position"]
        gripper = values["steps/observation/gripper_position"]
        inside, keep = keep_mask(steps, ranges[key], velocity, command[:, 0], gripper[:, 0],
                                 min_velocity, min_gripper)
        kept = np.flatnonzero(keep)
        langs = []
        for name in LANGUAGE:
            text = bytes(record[slice(*bytes_list(record, spans[name])[0])]).decode().strip()
            if text and text not in langs:
                langs.append(text)
        row = {"episode_key": key, "shard": Path(shard).name, "record": index, "steps": steps,
               "in_keep_ranges": int(inside.sum()), "frames": int(len(kept)), "langs": langs}
        rows.append(row)
        if len(kept) < min_frames:
            row["skipped"] = "too few frames"
            continue
        stem = folder / hashlib.sha1(key.encode()).hexdigest()
        arrays, size = {}, None
        for stream, name in CAMERAS.items():
            images = bytes_list(record, spans[name])
            if len(images) != steps:
                raise ValueError(f"{key}: {len(images)} {stream} images for {steps} steps")
            offsets = [0]
            with open(f"{stem}.{SUFFIX[stream]}.partial", "wb") as f:
                for step in kept:
                    a, b = images[step]
                    f.write(record[a:b])
                    offsets.append(offsets[-1] + b - a)
            os.replace(f"{stem}.{SUFFIX[stream]}.partial", f"{stem}.{SUFFIX[stream]}")
            arrays[f"{stream}_offsets"] = np.asarray(offsets, np.int64)
            arrays[f"{stream}_kind"] = np.ones(len(kept), np.uint8)
            a, b = images[kept[0]]
            size = size or jpeg_size(bytes(record[a:b]))
        for stream in ("depth_static", "depth_gripper"):
            open(f"{stem}.{SUFFIX[stream]}", "wb").close()
            arrays[f"{stream}_offsets"] = np.zeros(len(kept) + 1, np.int64)
        position = values["steps/observation/cartesian_position"]
        arrays["proprio"] = np.concatenate(
            [position, gripper, values["steps/observation/joint_position"], gripper], axis=1)[kept]
        arrays["actions"] = np.concatenate([velocity, command], axis=1)[kept]
        arrays["abs_actions"] = np.concatenate(
            [values["steps/action_dict/cartesian_position"], command], axis=1)[kept]
        arrays["orig_step"] = kept.astype(np.int64)
        for name in ("repaired", "depth_filled", "invalid"):
            arrays[name] = np.zeros(0, np.int64)
        if not all(np.isfinite(arrays[name]).all() for name in ("proprio", "actions", "abs_actions")):
            raise ValueError(f"{key}: non-finite values")
        np.savez(f"{stem}.partial.npz", **arrays)
        os.replace(f"{stem}.partial.npz", f"{stem}.npz")      # written last: marks it complete
        row.update(part=stem.name, frame_size=size)
    done.with_suffix(".partial").write_text(json.dumps(rows))
    os.replace(done.with_suffix(".partial"), done)
    return rows


def jpeg_size(data):
    """[height, width] from a JPEG's frame header."""
    position = 2
    while position < len(data):
        marker, length = data[position + 1], struct.unpack(">H", data[position + 2:position + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[position + 5:position + 9])
            return [height, width]
        position += 2 + length
    raise ValueError("no JPEG frame header")


# ----------------------------------------------------------------------------- build
def statistics(output, sessions):
    proprio = np.concatenate([np.load(output / f"{s['file']}.npz")["proprio"][:, 6:14]
                              for s in sessions]).astype(np.float64)
    actions = np.concatenate([np.load(output / f"{s['file']}.npz")["actions"]
                              for s in sessions]).astype(np.float64)
    def summary(x):
        return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(),
                "max": x.max(0).tolist(), "q01": np.quantile(x, 0.01, 0).tolist(),
                "q99": np.quantile(x, 0.99, 0).tolist()}
    return {"proprio": summary(proprio), "actions": summary(actions), "normalization": "minmax",
            "proprio_indices": list(range(6, 14)), "frames": int(len(actions))}


def build(args):
    from concurrent.futures import ProcessPoolExecutor

    output = Path(args.out)
    source = output / "source"
    source.mkdir(parents=True, exist_ok=True)
    (output / "sessions" / "_parts").mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        sys.exit(f"{output}/manifest.json exists: already built")
    settings = source / "settings.json"
    if args.episodes:
        episodes = json.loads(Path(args.episodes).read_text())
        keys = {e["episode_key"] for e in episodes}
        ranges = json.loads(Path(args.keep_ranges).read_text())
        (source / "episodes.json").write_text(json.dumps(episodes, indent=1) + "\n")
        (source / "keep_ranges.json").write_text(
            json.dumps({key: ranges[key] for key in sorted(keys) if key in ranges}) + "\n")
        settings.write_text(json.dumps({
            "shards": str(Path(args.shards).resolve()), "min_velocity": args.min_velocity,
            "min_gripper": args.min_gripper, "min_frames": args.min_frames}, indent=1) + "\n")
        shutil.copyfile(__file__, source / Path(__file__).name)
    episodes = json.loads((source / "episodes.json").read_text())
    ranges = json.loads((source / "keep_ranges.json").read_text())
    options = json.loads(settings.read_text())
    shards = Path(args.shards or options["shards"])
    names = sorted({Path(e["shard"]).name for e in episodes if e.get("shard")})
    if not names or any(not e.get("shard") for e in episodes):
        names = sorted(p.name for p in shards.glob("*.tfrecord-*"))
    if args.limit_shards:
        names = names[:args.limit_shards]
    wanted = {e["episode_key"]: ranges.get(e["episode_key"], []) for e in episodes}
    jobs = [(str(shards / name), str(output), wanted, options["min_velocity"],
             options["min_gripper"], options["min_frames"]) for name in names]
    print(f"BUILD {len(episodes)} episodes, {len(jobs)} shards", flush=True)
    found = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, rows in enumerate(pool.map(convert_shard, jobs, chunksize=1), 1):
            found.update({row["episode_key"]: row for row in rows})
            if done % 20 == 0 or done == len(jobs):
                print(f"SHARDS {done}/{len(jobs)}, {len(found)} episodes", flush=True)
    parts = output / "sessions" / "_parts"
    sessions, labels, skipped, start = [], [], [], 0
    for episode in episodes:                    # the list's order fixes the frame ids
        row = found.get(episode["episode_key"])
        if row is None or "part" not in row:
            skipped.append({"episode_key": episode["episode_key"],
                            "reason": "not found" if row is None else row["skipped"]})
            continue
        record = {"file": f"sessions/{start:07d}", "start": start, "end": start + row["frames"] - 1,
                  "frames": row["frames"], "episode_key": row["episode_key"], "shard": row["shard"],
                  "record": row["record"], "steps": row["steps"],
                  "in_keep_ranges": row["in_keep_ranges"], "frame_size": row["frame_size"],
                  "langs": row["langs"]}
        for suffix in list(SUFFIX.values()) + ["npz"]:        # npz last, as the writer
            os.replace(parts / f"{row['part']}.{suffix}", output / f"{record['file']}.{suffix}")
        labels += [(record["start"], record["end"], 0, 0, lang) for lang in row["langs"]]
        sessions.append(record)
        start += row["frames"]
    shutil.rmtree(parts)
    np.savez(output / "labels.npz",
             start=np.array([r[0] for r in labels], np.int64), end=np.array([r[1] for r in labels], np.int64),
             task=np.array([r[2] for r in labels], np.int64), source=np.array([r[3] for r in labels], np.int64),
             lang=np.array([r[4] for r in labels]))
    strings = sorted({""} | {r[4] for r in labels})
    (output / "text_strings.json").write_text(json.dumps(strings, indent=1) + "\n")
    (output / "annotations.json").write_text(json.dumps({"train": {}, "eval": {}}) + "\n")
    if args.stats_from:
        shutil.copyfile(Path(args.stats_from) / "global_stats.json", output / "global_stats.json")
    else:
        (output / "global_stats.json").write_text(json.dumps(statistics(output, sessions), indent=2) + "\n")
    size = sum(os.path.getsize(output / f"{s['file']}.{SUFFIX[x]}") for s in sessions for x in STREAMS)
    sizes = sorted({tuple(s["frame_size"]) for s in sessions})
    manifest = {
        "format": "packed", "split": args.split, "dataset": "droid", "sessions": sessions,
        "tasks": ["droid"], "invalid": [], "repaired": [], "depth_filled": [],
        "frames": start, "labels": {"official": len(labels), "oracle": 0},
        "episodes": len(sessions), "skipped": skipped, "fps": FPS,
        "frame_size": {"static": list(sizes[0]), "gripper": list(sizes[0])} if len(sizes) == 1 else
                      [list(s) for s in sizes],
        "encoding": {"static": "exterior_image_1_left, the RLDS JPEG bytes, native size",
                     "gripper": "wrist_image_left, the RLDS JPEG bytes, native size",
                     "depth": "none (empty streams)",
                     "kinds": "all 1: the loader keeps the frame's own size (no square resize)"},
        "filter": {"keep_ranges": "DROID keep_ranges_1_0_1, [start, end)",
                   "min_velocity": options["min_velocity"], "min_gripper": options["min_gripper"],
                   "min_frames": options["min_frames"],
                   "steps": sum(s["steps"] for s in sessions),
                   "in_keep_ranges": sum(s["in_keep_ranges"] for s in sessions), "kept": start},
        "proprio": "[0:6] cartesian_position, [6] gripper_position, [7:14] joint_position, "
                   "[14] gripper_position",
        "actions": "action_dict/cartesian_velocity (6) + action_dict/gripper_position (1)",
        "abs_actions": "action_dict/cartesian_position (6) + action_dict/gripper_position (1)",
        "notes": "16:9 frames: letterboxed into the square view slots (data.layout pair | stack); "
                 "the flow mask follows the views' aspect (view_aspect)",
        "bytes": int(size), "source": {"shards": str(shards)},
        "state_dim": 8, "action_dim": 7,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Packed {len(sessions)} episodes ({len(skipped)} skipped), {start} frames of "
          f"{manifest['filter']['steps']} steps ({manifest['filter']['in_keep_ranges']} in keep "
          f"ranges), {len(labels)} labels, {size / 2**30:.2f} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--shards", type=Path, default=None, help="folder of the tfrecord shards")
    make.add_argument("--episodes", type=Path, default=None,
                      help="JSON list of {episode_key, shard}; omit to rebuild from <out>/source")
    make.add_argument("--keep-ranges", type=Path, default=None)
    make.add_argument("--split", default="training")
    make.add_argument("--stats-from", type=Path, default=None,
                      help="packed folder whose global_stats.json to copy (validation split)")
    make.add_argument("--min-velocity", type=float, default=0.0)
    make.add_argument("--min-gripper", type=float, default=0.0)
    make.add_argument("--min-frames", type=int, default=32)
    make.add_argument("--workers", type=int, default=32)
    make.add_argument("--limit-shards", type=int, default=0, help="smoke runs")
    args = parser.parse_args()
    if args.episodes and not (args.shards and args.keep_ranges):
        parser.error("--episodes needs --shards and --keep-ranges")
    build(args)


if __name__ == "__main__":
    main()
