"""CALVIN as frame-level play data: `CalvinFrameDataset`, the episodic dataset
(dawn/data/episode.py) with labelled windows inside long play sessions.

Why CALVIN needs more than `EpisodeDataset`. A DROID episode is one task with one set of
instructions: every frame belongs to exactly one episode, and an instruction describes the
whole of it. CALVIN is different:

- it is recorded as long play sessions (thousands of frames, many behaviours one after the
  other), not as episodes; an instruction describes a window of ~64 frames inside a session;
- windows overlap: the official annotation and the oracle's executions ("P1": the scene
  events detected in the recordings, labels.npz source 1) cover the same frames with
  different, sometimes several, tasks; most frames are covered by no window at all;
- so a sample is a (window, anchor) pair, and its target frame and action chunk have to stop
  at the window's end, or the motion runs into the next behaviour; an anchor without a
  window is a session sample with the empty instruction;
- tasks are named (34 of them, very unequal in frequency), and the instruction is drawn
  among the task's training phrases (annotations.json), which the task-balanced plans and
  per-task validation build on.

The samples are the same as `EpisodeDataset`'s (`make_sample`), so CALVIN and DROID folders
train together (`JointDataset`).
"""

import json

import numpy as np

from dawn.data.calvin.desk import DeskRecolour, sample_desk
from dawn.data.episode import EpisodeDataset

OFFICIAL, ORACLE = 0, 1   # labels.npz `source`: the dataset's own annotation | the oracle
SAMPLING = ("pairs", "balanced", "balanced_full", "frame")
LABELS = ("official", "oracle")


class CalvinFrameDataset(EpisodeDataset):
    """Samples anchored anywhere in the play sessions: a labelled anchor uses its window (the
    target frame t + k and the action chunk stop at the window's last frame), an anchor that
    no window covers takes its session as the segment and the instruction "". Options
    besides `EpisodeDataset`'s:

    paraphrase draw any training phrase of the label's task
    tasks      optional filter (task-specific finetuning: labelled samples only)
    labels     official: the dataset's own annotation only; oracle: also the oracle's labels
    sampling   pairs:    every labelled (window, anchor) pair once per epoch, plus
                         `empty_frac` of the epoch from unlabelled anchors
               balanced: a fixed draw per epoch, `empty_frac` of it from unlabelled anchors and
                         the rest spread evenly over the tasks (then over the frames of a
                         task's windows); the label is fixed by the draw
               balanced_full: every task as many samples as the largest task has pairs: each
                         task's labelled pairs tiled (whole shuffled copies, then a remainder
                         without replacement), so every labelled pair is used every epoch and
                         the tasks are equally frequent; plus `empty_frac` unlabelled anchors
               frame:    every valid anchor once per epoch; a labelled anchor takes one of the
                         windows covering it at random, an unlabelled one the empty instruction
    text_drop  probability of replacing a labelled sample's instruction with ""
    """

    HELD_OUT = dict(labels="official", sampling="pairs", empty_frac=0.0)

    def __init__(self, data, tasks=None, labels="oracle", sampling="pairs", empty_frac=0.15,
                 samples_per_epoch=None, plan_seed=0, desk_recolour=0.0, **options):
        if labels not in LABELS or sampling not in SAMPLING:
            raise ValueError(f"labels in {LABELS}, sampling in {SAMPLING}")
        if not 0.0 <= empty_frac < 1.0:
            raise ValueError("empty_frac in [0, 1)")
        self.labels, self.sampling, self.task_filter = labels, sampling, tasks
        # task-filtered finetuning: labelled samples only
        self.empty_frac = 0.0 if tasks else float(empty_frac)
        self.samples_per_epoch, self.plan_seed = samples_per_epoch, plan_seed
        if not 0.0 <= desk_recolour <= 1.0:
            raise ValueError("desk_recolour in [0, 1]")
        self.desk_recolour = float(desk_recolour)
        super().__init__(data, **options)

    def augmentation(self, rng, static):
        """+ with probability desk_recolour a random wood for the desk (calvin/desk.py); off
        (0): the same draws as without it."""
        parameters = super().augmentation(rng, static)
        if self.desk_recolour > 0 and rng.random() < self.desk_recolour:
            desk = sample_desk(rng, static)
            if desk is not None:
                parameters["recolour"] = DeskRecolour(desk)
        return parameters

    # ---- index ------------------------------------------------------------
    def _read_labels(self, table):
        self.phrases = json.loads((self.root / "annotations.json").read_text())["train"]
        keep = np.ones(len(table["start"]), bool)
        if self.labels == "official":
            keep &= table["source"] == OFFICIAL
        if self.task_filter:
            keep &= np.isin(table["task"], [self.tasks.index(t) for t in self.task_filter])
        self.label_start = table["start"][keep].astype(np.int64)
        self.label_end = table["end"][keep].astype(np.int64)
        self.label_task = table["task"][keep].astype(np.int64)
        self.label_source = table["source"][keep].astype(np.int64)
        self.label_lang = [str(x) for x in table["lang"][keep]]

    def _build_index(self, invalid):
        """Labelled (window, anchor) pairs, the unlabelled anchors, and a lookup of the
        windows covering a frame."""
        super()._build_index(invalid)
        tail, size = self._tail, int(self.session_ends.max()) + 2
        counts = np.maximum(self.label_end - tail - self.label_start + 1, 0)
        label_of = np.repeat(np.arange(len(counts)), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        frames = self.label_start[label_of] + offsets
        ok = self._clear(frames)
        self.pair_label, self.pair_frame = label_of[ok], frames[ok]
        covered = np.zeros(size, bool)
        covered[self.pair_frame] = True
        self.free_frame = self.anchors[~covered[self.anchors]]
        # `frame` sampling: every valid anchor, labels looked up per sample
        self.all_frame = np.sort(np.concatenate([np.unique(self.pair_frame), self.free_frame]))
        order = np.argsort(self.label_start, kind="stable")
        self._sorted_label, self._sorted_start = order, self.label_start[order]
        self._max_len = int((self.label_end - self.label_start).max()) + 1 if len(order) else 0

    def _build_plan(self):
        rng = np.random.default_rng(self.plan_seed)
        if self.sampling == "frame":
            self.plan_frame = self.all_frame
            self.plan_label = np.full(len(self.all_frame), -2, np.int64)  # -2: look up
            return
        if self.sampling == "pairs":
            n_empty = self._empty_count(len(self.pair_frame))
            self.plan_frame = np.concatenate([self.pair_frame, self._empty(rng, n_empty)])
            self.plan_label = np.concatenate([self.pair_label, np.full(n_empty, -1, np.int64)])
            return
        pair_task = self.label_task[self.pair_label]
        if self.sampling == "balanced_full":
            present, counts = np.unique(pair_task, return_counts=True)
            target = int(counts.max())
            picks = []
            for task in present:
                rows = np.where(pair_task == task)[0]
                whole, rest = divmod(target, len(rows))
                parts = [rng.permutation(rows) for _ in range(whole)]
                parts.append(rng.permutation(rows)[:rest])
                picks.append(np.concatenate(parts))
            picks = np.concatenate(picks)
            labelled = len(picks)
            n_empty = self._empty_count(labelled)
            empty = self._empty(rng, n_empty)
            order = rng.permutation(labelled + n_empty)
            self.plan_frame = np.concatenate([self.pair_frame[picks], empty])[order]
            self.plan_label = np.concatenate([self.pair_label[picks],
                                              np.full(n_empty, -1, np.int64)])[order]
            return
        n = int(self.samples_per_epoch or (len(self.pair_frame) + len(self.free_frame)))
        n_empty = int(round(n * self.empty_frac)) if len(self.free_frame) else 0
        present = np.unique(pair_task)
        task_draw = present[rng.integers(len(present), size=n - n_empty)]
        label = np.empty(n - n_empty, np.int64)
        frame = np.empty(n - n_empty, np.int64)
        for task in present:
            rows = np.where(pair_task == task)[0]
            where = np.where(task_draw == task)[0]
            pick = rows[rng.integers(len(rows), size=len(where))]
            label[where], frame[where] = self.pair_label[pick], self.pair_frame[pick]
        empty = self._empty(rng, n_empty)
        order = rng.permutation(n)  # the sampler shuffles too; this only mixes the kinds
        self.plan_frame = np.concatenate([frame, empty])[order]
        self.plan_label = np.concatenate([label, np.full(n_empty, -1, np.int64)])[order]

    def _empty_count(self, labelled):
        """Unlabelled samples so that they are `empty_frac` of the epoch."""
        if not len(self.free_frame):
            return 0
        return int(round(labelled * self.empty_frac / (1 - self.empty_frac)))

    def _empty(self, rng, count):
        if not count:
            return np.zeros(0, np.int64)
        return self.free_frame[rng.integers(len(self.free_frame), size=count)]

    def covering(self, frame):
        """Labels whose anchors include `frame`."""
        lo = np.searchsorted(self._sorted_start, frame - self._max_len, side="left")
        hi = np.searchsorted(self._sorted_start, frame, side="right")
        rows = self._sorted_label[lo:hi]
        return rows[(self.label_end[rows] - 1 - self.action_offset) >= frame]

    def summary(self):
        kinds = np.bincount(np.where(self.plan_label == -1, 0, 1), minlength=2)
        return {"samples": len(self), "labels": len(self.label_start),
                "oracle_labels": int((self.label_source == ORACLE).sum()),
                "labelled_anchor_pairs": len(self.pair_frame),
                "unlabelled_anchors": len(self.free_frame), "empty_samples": int(kinds[0]),
                "sampling": self.sampling}

    # ---- sample -----------------------------------------------------------
    def pick(self, index, rng):
        frame, label = int(self.plan_frame[index]), int(self.plan_label[index])
        if label == -2:
            options = self.covering(frame)
            label = -1 if len(options) == 0 else int(
                options[0] if len(options) == 1 else options[rng.integers(len(options))])
        if label < 0:
            session = self.session_index(frame)
            return (frame, label, int(self.session_starts[session]),
                    int(self.session_ends[session]), "", None)
        lang, task = self.instruction(label), self.tasks[self.label_task[label]]
        if self.text_drop > 0 and rng.random() < self.text_drop:
            lang, task = "", None
        return frame, label, int(self.label_start[label]), int(self.label_end[label]), lang, task

    def sample_tasks(self):
        """Task name of every sample index (None: unlabelled or looked up per sample)."""
        return [self.tasks[self.label_task[label]] if label >= 0 else None
                for label in self.plan_label]

    def instruction_at(self, index):
        """The instruction of sample `index` before paraphrasing ("" if unlabelled)."""
        label = int(self.plan_label[int(index)])
        return self.instruction(label) if label >= 0 else ""

    def instruction(self, label):
        """Text of a label before paraphrasing: the official annotation, or for an oracle
        execution the task's first training phrase."""
        lang = self.label_lang[label]
        if lang:
            return lang
        task = self.tasks[self.label_task[label]]
        return (self.phrases.get(task) or [task.replace("_", " ")])[0]
