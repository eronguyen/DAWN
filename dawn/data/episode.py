"""Episodic data: every frame of an episode is a sample, with one of the episode's
instructions. The base dataset of DAWN; DROID is read with it as is, CALVIN with
`dawn.data.calvin.frame.CalvinFrameDataset`, which adds labelled windows inside long play
sessions on top of it. Both give the same samples (`make_sample`).

A data folder (docs/dataset.md; written by dawn/data/calvin/prepare.py, dawn/data/droid/prepare.py):

    manifest.json      "format": "packed", sessions (file, start, end, frames), tasks, invalid
    sessions/          per session: the views' compressed frames + offsets, proprio, actions
    labels.npz         labelled segments: start, end (inclusive, global frame ids), task, source,
                       lang; for an episodic dataset every label spans a whole session (an
                       episode), and an episode may have several (paraphrased) instructions
    global_stats.json  min/max of the 8 proprio inputs and the 7-dim action
    annotations.json   training phrases per task, the evaluation phrase per task
    text_cache_clip/   CLIP states of every instruction (dawn/scripts/encode_text.py)
    validation/        the held-out split, same layout; normalized with the training statistics

A sample is anchored at frame t of an episode: the observation at t, the target at
min(t + k, episode end), the action chunk from t (padded past the end), and one of the
episode's instructions, drawn at random per sample (`paraphrase`; else the first). Every
valid anchor is one sample per epoch, so every frame counts once, however many
instructions its episode has. Anchors whose reach includes an invalid (unreadable) frame
are left out; an episode without instructions gives the empty instruction "".

`JointDataset`: several folders (e.g. CALVIN + DROID) as one training set.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from dawn.models.encoder.clip import CACHE_NAME, TEXT_DIM, TEXT_LEN, text_key

from .common.layout import SIDE, check_layout
from .common.packed import open_session
from .common.sample import (COLOUR_JITTER, CENTER, TARGETS, action_chunk, crop_box, normalize,
                            proprio_stats,
                     observation_image, sample_augmentation, to_model_range)

LATENT_BLOCK = 64      # frames per quantization block of the latent cache (encode_latents.py)


class EpisodeDataset(Dataset):
    """Every valid frame of every episode, once per epoch; see the module docstring.

    target     none | flow (the observation pair t, t + k: the model runs RAFT on it) |
               future_rgb (the observation at t + k)
    k          target horizon (stops at the episode's end)
    action_offset  the paper's DAWN trained on actions[t+1:]; 0 aligns the chunk with frame t
    paraphrase draw the instruction among the episode's (else its first)
    slot_dropout   probability of blanking the wrist view (training)
    image_size, layout  the observation (common/layout.py)
    text_drop  probability of replacing a sample's instruction with ""
    proprio    the proprio columns read (common/sample.py PROPRIO; None: the folder's stored)
    latent_cache  a folder of dawn/scripts/encode_latents.py; samples then carry
               `observation_latent` and `motion_latent` [4, h, w] of the anchor frame, and the
               views are not augmented (the cache is of the un-augmented view)
    """

    HELD_OUT = {}   # options of the validation split besides the builder's (no augmentation)

    def __init__(self, data, text_cache=None, split="training", target="none", k=10,
                 action_horizon=10, action_offset=0, paraphrase=True, augment=True,
                 slot_dropout=0.15, image_size=SIDE, text_shape=(TEXT_LEN, TEXT_DIM),
                 layout="pair", latent_cache=None, colour_jitter=None, text_drop=0.0,
                 proprio=None):
        if not 0.0 <= text_drop <= 1.0:
            raise ValueError("text_drop in [0, 1]")
        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
        check_layout(layout)
        self.root = Path(data)
        self.text_cache = Path(text_cache) if text_cache else self.root / CACHE_NAME
        self.text_shape = tuple(text_shape)
        self.target, self.k, self.layout = target, int(k), layout
        self.action_horizon, self.action_offset = int(action_horizon), int(action_offset)
        self.paraphrase, self.augment = bool(paraphrase), bool(augment)
        self.slot_dropout, self.image_size = float(slot_dropout), int(image_size)
        self.text_drop = float(text_drop)
        self.colour_jitter = {k: tuple(float(x) for x in v) for k, v in (colour_jitter or {}).items()}
        unknown = set(self.colour_jitter) - set(COLOUR_JITTER)
        if unknown:
            raise ValueError(f"colour_jitter keys in {sorted(COLOUR_JITTER)}, got {sorted(unknown)}")
        self.stats = proprio_stats(self.root, proprio)
        self._rng = None
        self.latent_cache = None if latent_cache is None else Path(latent_cache)
        if self.latent_cache is not None:
            cached = json.loads((self.latent_cache / "manifest.json").read_text())
            size = int(cached.get("image_size", cached.get("canvas")))   # older caches: canvas
            if cached["layout"] != layout or size != self.image_size or int(cached["k"]) != self.k:
                raise ValueError(f"latent cache {self.latent_cache} is {cached['layout']} {size} "
                                 f"k={cached['k']}, not {layout} {image_size} k={k}")
            self.augment = False
        self.split = split
        self.data_root = self.root if split == "training" else self.root / split
        manifest = json.loads((self.data_root / "manifest.json").read_text())
        if manifest.get("format") != "packed":
            raise ValueError(f"{self.data_root}: expected packed data (manifest format: packed)")
        if manifest.get("split", "training") != split:
            raise ValueError(f"{self.data_root} is the {manifest.get('split')!r} split, not {split!r}")
        self.sessions = manifest["sessions"]
        self.tasks = manifest["tasks"]
        self.session_starts = np.array([s["start"] for s in self.sessions], np.int64)
        self.session_ends = np.array([s["end"] for s in self.sessions], np.int64)
        self._read_labels(np.load(self.data_root / "labels.npz"))
        self._build_index(manifest["invalid"])
        self._build_plan()

    # ---- index ------------------------------------------------------------
    def _read_labels(self, table):
        """Labels of whole episodes: their instructions, grouped per episode."""
        self.label_start = table["start"].astype(np.int64)
        self.label_end = table["end"].astype(np.int64)
        self.label_lang = [str(x) for x in table["lang"]]
        session = np.searchsorted(self.session_starts, self.label_start, side="right") - 1
        whole = (self.label_start == self.session_starts[session]) \
            & (self.label_end == self.session_ends[session])
        if not whole.all():
            row = int(np.flatnonzero(~whole)[0])
            raise ValueError(f"{self.data_root}: label {row} ({self.label_start[row]}..."
                             f"{self.label_end[row]}) is not a whole episode; windows inside "
                             "sessions are read with dawn.data.calvin.frame.CalvinFrameDataset")
        self.episode_labels = [np.flatnonzero(session == s) for s in range(len(self.sessions))]

    def _build_index(self, invalid):
        """Valid anchors: t + reach stays clear of unreadable frames; an episode's last
        `1 + action_offset` frames are not anchors (no action left)."""
        size = int(self.session_ends.max()) + 2
        reach = max(self.k, self.action_offset + self.action_horizon - 1)
        bad = np.zeros(size, np.int64)
        bad[np.asarray(invalid, np.int64)] = 1
        bad_prefix = np.concatenate([[0], np.cumsum(bad)])

        def clear(t):  # no unreadable frame in [t, t + reach]
            hi = np.minimum(t + reach + 1, size)
            return bad_prefix[hi] - bad_prefix[t] == 0

        self._clear, self._tail = clear, 1 + self.action_offset
        anchors = np.concatenate([np.arange(s, e - self._tail + 1)
                                  for s, e in zip(self.session_starts, self.session_ends)])
        self.anchors = anchors[clear(anchors)]

    def _build_plan(self):
        self.plan_frame = self.anchors

    def __len__(self):
        return len(self.plan_frame)

    def summary(self):
        return {"samples": len(self), "episodes": len(self.sessions),
                "labelled_episodes": sum(len(rows) > 0 for rows in self.episode_labels),
                "labels": len(self.label_start)}

    # ---- sample -----------------------------------------------------------
    def pick(self, index, rng):
        """(anchor frame, label row or -1, first and last frame of its segment, instruction,
        task for the paraphrase draw or None) of sample `index`."""
        frame = int(self.plan_frame[index])
        session = self.session_index(frame)
        first, last = int(self.session_starts[session]), int(self.session_ends[session])
        rows = self.episode_labels[session]
        if len(rows) == 0:
            return frame, -1, first, last, "", None
        label = int(rows[rng.integers(len(rows))] if self.paraphrase and len(rows) > 1 else rows[0])
        lang = self.label_lang[label]
        if self.text_drop > 0 and rng.random() < self.text_drop:
            lang = ""
        return frame, label, first, last, lang, None

    def instruction_at(self, index):
        """The instruction of sample `index` before paraphrasing ("" if unlabelled)."""
        rows = self.episode_labels[self.session_index(int(self.plan_frame[int(index)]))]
        return self.label_lang[int(rows[0])] if len(rows) else ""

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = self.rng()
        frame, label, first, last, lang, task = self.pick(index, rng)
        session = self.session_index(frame)
        static, gripper, proprio, actions = self.session(session)
        base = int(self.session_starts[session])
        segment = slice(first - base, last - base + 1)
        sample = self.make_sample(static[segment], gripper[segment], proprio[segment],
                                  actions[segment], frame - first, lang, task)
        sample["play_frame"] = torch.tensor(frame)
        sample["play_label"] = torch.tensor(label)
        if self.latent_cache is not None:
            sample.update(self.cached_latents(session, frame - base))
        return sample

    def augmentation(self, rng, static):
        """A training sample's augmentation parameters (common/sample.py), from its main-camera
        frame `static`; a subclass may add a `recolour` (calvin/frame.py: the desk)."""
        return sample_augmentation(rng, self.colour_jitter)

    def make_sample(self, static, gripper, proprio, actions, frame, lang, task):
        """One sample at `frame` of a segment (an episode, or a label's window): the
        target frame and the action chunk stop at the segment's last frame. `task` (CALVIN)
        draws the instruction among the task's training phrases; None keeps `lang`."""
        rng = self.rng()
        later = min(frame + self.k, len(static) - 1)
        parameters = self.augmentation(rng, static[frame]) if self.augment else None
        instruction = lang
        if self.paraphrase and task is not None:
            choices = self.phrases.get(task) or [instruction]
            instruction = choices[int(rng.integers(len(choices)))]
        chunk, padding = action_chunk(actions, frame, self.action_horizon, self.action_offset)
        hidden, mask = self.text(instruction)
        drop = bool(self.augment and rng.random() < self.slot_dropout)

        def view(t, jitter=True):
            augment = parameters if jitter or parameters is None else dict(
                parameters, colour=None, recolour=None)
            return observation_image(static[t], gripper[t], augment, drop_wrist=drop,
                                     size=self.image_size, layout=self.layout)

        sample = {
            "video": to_model_range(view(frame)).unsqueeze(1),
            "proprio": torch.from_numpy(proprio[frame].copy()),
            "action": torch.from_numpy(chunk),
            "action_is_pad": torch.from_numpy(padding),
            "text_hidden_states": hidden,
            "text_attention_mask": mask,
        }
        if self.target == "future_rgb":
            sample["target_image"] = to_model_range(view(later))
        elif self.target == "flow":
            # RAFT sees the frames without colour jitter or recolouring (its hue would not
            # matter, but the flow is of the scene, not of the augmentation)
            sample["flow_pair"] = torch.from_numpy(np.stack([view(frame, False), view(later, False)]))
            # width / height of the (cropped) views: the flow mask's content boxes (DROID 16:9)
            _, _, crop_h, crop_w = crop_box(*static[frame].shape[:2], CENTER)
            sample["view_aspect"] = torch.tensor(crop_w / crop_h, dtype=torch.float32)
        return sample

    # ---- data -------------------------------------------------------------
    @lru_cache(maxsize=64)
    def text(self, instruction):
        with np.load(self.text_cache / f"{text_key(instruction)}.npz", allow_pickle=False) as source:
            hidden = source["hidden_states"].astype(np.float16)
            mask = source["attention_mask"].astype(bool)
        if hidden.shape != self.text_shape or mask.shape != self.text_shape[:1]:
            raise ValueError("Text cache shape mismatch")
        return torch.from_numpy(hidden), torch.from_numpy(mask)

    def rng(self):
        if self._rng is None:       # per worker: the trainer seeds each worker differently
            self._rng = np.random.default_rng(torch.initial_seed())
        return self._rng

    def session_index(self, frame):
        return int(np.searchsorted(self.session_starts, frame, side="right") - 1)

    @lru_cache(maxsize=64)
    def session(self, index):
        record = self.sessions[index]
        frames, proprio, actions = open_session(self.data_root, record)
        proprio, actions = normalize(proprio, actions, self.stats)
        static, gripper = frames["static"], frames["gripper"]
        if not len(static) == len(gripper) == len(actions) == record["frames"]:
            raise ValueError(f"Session length mismatch: {self.data_root / record['file']}")
        return static, gripper, proprio, actions

    @lru_cache(maxsize=256)
    def _latent_arrays(self, session):
        """Memory-mapped uint8 latents and their scales of one session."""
        stem = self.latent_cache / Path(self.sessions[session]["file"]).name
        with np.load(f"{stem}.scales.npz") as scales:
            scales = {key: scales[key] for key in scales.files}
        return LATENT_BLOCK, {name: (np.load(f"{stem}.{name}.npy", mmap_mode="r"),
                              scales[f"{name}_lo"], scales[f"{name}_scale"])
                       for name in ("observation", "motion")}

    def cached_latents(self, session, index):
        block, arrays = self._latent_arrays(session)
        out = {}
        for name, (q, lo, scale) in arrays.items():
            value = q[index].astype(np.float32) * scale[index // block][:, None, None] \
                + lo[index // block][:, None, None]
            out[f"{name}_latent"] = torch.from_numpy(value)
        return out


class JointDataset(ConcatDataset):
    """Several folders trained together (data.extra): one concatenation, so a sample is
    drawn from a folder in proportion to its size. Each folder keeps its own dataset class,
    statistics, annotations and text cache; their samples have the same keys."""

    def __init__(self, parts):
        """parts: [(name, dataset)], the first one the main data."""
        self.names = [name for name, _ in parts]
        super().__init__([dataset for _, dataset in parts])

    def summary(self):
        total = len(self)
        return {name: dict(dataset.summary(), share=round(len(dataset) / total, 4))
                for name, dataset in zip(self.names, self.datasets)}
