"""Reader of the packed sessions of a play folder (dawn/data/episode.py; written by
dawn/data/calvin/prepare.py and dawn/data/droid/prepare.py): per session and per stream, the frames'
compressed bytes back to back in one file, with per-frame offsets. The files are
memory-mapped, so a whole split sits compressed in the page cache once, shared by every
loader process, and a frame is one slice plus one small decode.

    sessions/<start>.static.jpg        the main camera (CALVIN: rgb_static 200 px, PIL JPEG q75)
    sessions/<start>.gripper.jpg       the wrist camera (CALVIN: rgb_gripper 84 px, JPEG q75)
    sessions/<start>.depth_*.png       depth, uint16 PNG in 0.1 mm units (optional: never read
                                       in training, a copy may leave them out)
    sessions/<start>.npz               proprio [T,15], actions [T,7], <stream>_offsets [T+1],
                                       static_kind / gripper_kind [T]: 0 (RAW) a frame whose
                                       static view is resized to 224 px on decode (CALVIN);
                                       1 (FINAL) a frame kept at its own size (DROID, PNGs)
"""

import io
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
DEPTH_SCALE = 10000.0          # uint16 units per metre: 0.1 mm
STREAMS = ("static", "gripper", "depth_static", "depth_gripper")
SUFFIX = {"static": "static.jpg", "gripper": "gripper.jpg",
          "depth_static": "depth_static.png", "depth_gripper": "depth_gripper.png"}
RAW, FINAL = 0, 1              # frame kinds of the RGB streams

_DECODED = OrderedDict()       # per-process cache: t and t + k are often decoded twice
_DECODED_MAX = 512


def decode_rgb(data, kind, resize):
    """JPEG of a raw frame (resized to `resize` like the window export) or PNG of a final one."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if kind == RAW and resize and image.size != (resize, resize):
        image = image.resize((resize, resize), Image.Resampling.BILINEAR)
    return np.asarray(image, np.uint8)


def decode_depth(data):
    return np.asarray(Image.open(io.BytesIO(data)), np.uint16).astype(np.float32) / DEPTH_SCALE


class PackedFrames:
    """Array-like view of one stream of one session: `frames[i]` decodes frame i,
    `frames[a:b]` is a view, `len(frames)` and `frames.shape` as for an array. The file is
    opened on first access."""

    def __init__(self, path, offsets, kinds=None, stream="static", start=0, stop=None,
                 blob=None):
        self.path, self.offsets, self.kinds, self.stream = str(path), offsets, kinds, stream
        self.start = int(start)
        self.stop = int(len(offsets) - 1 if stop is None else stop)
        self._blob = blob

    @property
    def blob(self):
        if self._blob is None:
            self._blob = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._blob

    def __len__(self):
        return self.stop - self.start

    @property
    def shape(self):
        size = {"static": IMAGE_SIZE, "gripper": 84, "depth_static": 200, "depth_gripper": 84}
        side = size[self.stream]
        return (len(self), side, side) + (() if self.stream.startswith("depth") else (3,))

    def __getitem__(self, index):
        if isinstance(index, slice):
            begin, end, step = index.indices(len(self))
            if step != 1:
                raise ValueError("PackedFrames slices need step 1")
            return PackedFrames(self.path, self.offsets, self.kinds, self.stream,
                                self.start + begin, self.start + max(begin, end), self._blob)
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        frame = self.start + index
        key = (self.path, frame)
        value = _DECODED.get(key)
        if value is None:
            data = bytes(self.blob[int(self.offsets[frame]):int(self.offsets[frame + 1])])
            if self.stream.startswith("depth"):
                value = decode_depth(data)
            else:
                kind = RAW if self.kinds is None else int(self.kinds[frame])
                value = decode_rgb(data, kind, IMAGE_SIZE if self.stream == "static" else None)
            value.flags.writeable = False
            _DECODED[key] = value
            if len(_DECODED) > _DECODED_MAX:
                _DECODED.popitem(last=False)
        else:
            _DECODED.move_to_end(key)
        return value


def open_session(root, record):
    """{stream: PackedFrames}, proprio [T,15], actions [T,7] of one manifest session record."""
    stem = Path(root) / record["file"]
    with np.load(f"{stem}.npz", allow_pickle=False) as meta:
        meta = {key: meta[key] for key in meta.files}
    frames = {stream: PackedFrames(f"{stem}.{SUFFIX[stream]}", meta[f"{stream}_offsets"],
                                   meta.get(f"{stream}_kind"), stream) for stream in STREAMS}
    return frames, meta["proprio"], meta["actions"]
