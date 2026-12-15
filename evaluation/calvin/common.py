"""Shared by the policy side and the simulator side: paths, receipts, and the messages
between them (arrays travel as raw bytes, so the simulator needs only numpy)."""

import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]     # the repository (holds `dawn/`, `evaluation/`)
HERE = Path(__file__).resolve().parent


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


class Progress:
    """The evaluation's progress over all lanes, from the receipts in `output`: the process
    title "dawn-eval 173/1000 len 3.80 eta 1h01m <run>/<eval folder>". The rate is over the
    receipts written since this process started (their file times, the last 200 at most), so
    every process shows the same ETA, and model loading or an earlier session's receipts do
    not skew it."""

    def __init__(self, output, total):
        self.output, self.total = Path(output), total
        self.completed, self.written = {}, {}   # receipt name -> tasks done in a row / mtime
        self.started = time.time()

    def update(self):
        for path in (self.output / "receipts").glob("*.json"):
            if path.name not in self.completed:
                try:
                    self.completed[path.name] = json.loads(path.read_text())["completed"]
                    self.written[path.name] = path.stat().st_mtime
                except (OSError, ValueError, KeyError):
                    continue

    def title(self):
        self.update()
        done = len(self.completed)
        text = f"dawn-eval {done}/{self.total}"
        if done:
            text += f" len {sum(self.completed.values()) / done:.2f}"
        recent = sorted(t for t in self.written.values() if t >= self.started)[-200:]
        if len(recent) >= 2 and recent[-1] > recent[0]:
            rate = (len(recent) - 1) / (recent[-1] - recent[0])
            text += f" eta {duration((self.total - done) / rate)}"
        return f"{text} {self.output.parent.name}/{self.output.name}"


def duration(seconds):
    """1h02m / 3m05s (as dawn.log.duration; the simulator side does not import dawn)."""
    seconds = max(int(seconds), 0)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


def action_seed(chain, subtask, step):
    return chain * 1_000_000 + subtask * 1_000 + step


def pack(array):
    array = np.ascontiguousarray(array)
    return array.tobytes(), array.shape, str(array.dtype)


def unpack(packed):
    data, shape, dtype = packed
    return np.frombuffer(data, dtype=dtype).reshape(shape)
