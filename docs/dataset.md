# Datasets

DAWN reads one data format, the **data folder** (a "play folder"): every recorded frame of a
dataset, packed as sessions, with the instructions as a table of labelled frame ranges. CALVIN
and DROID are both prepared into it, and any number of folders can be trained together.

Two dataset classes read it, and give the same samples:

- `EpisodeDataset` (`dawn/data/episode.py`), the base, for episodic data such as DROID: a
  session is an episode, every label spans a whole episode (one per instruction; DROID has up
  to three paraphrases), every valid frame is one sample per epoch with one of its
  episode's instructions drawn at random, and the target is `min(t + k, episode end)`.
- `CalvinFrameDataset` (`dawn/data/calvin/frame.py`), for CALVIN: long play sessions with
  overlapping labelled windows inside them and unlabelled frames
  between; the target and the action chunk stop at a window's end; task-balanced sampling
  plans. Its docstring says why CALVIN needs it.

The frames are read through `dawn/data/common/packed.py`.
Folders kept elsewhere are linked into `data/` (see `docs/installation.md`).

## 1. Structure

### 1.1 A data folder

```
data/calvin_play_v2/
  sessions/
    0053819.static.jpg          every main-camera frame of the session (CALVIN: 200 px JPEG
                                q75), the compressed bytes back to back in one file
    0053819.gripper.jpg         wrist camera (CALVIN: 84 px JPEG q75)
    0053819.depth_static.png    depth, uint16 PNG in 0.1 mm (never read in training; DROID: empty)
    0053819.depth_gripper.png
    0053819.npz                 proprio [T, 15], actions [T, 7], abs_actions [T, 7] (optional),
  labels.npz                    labelled segments: start, end (inclusive, global frame
                                numbers), task, source (0 the dataset's own annotation,
                                1 CALVIN's oracle), lang
  manifest.json                 "format": "packed", sessions [{file, start, end, frames}],
                                tasks, invalid (unreadable frames), ...
  global_stats.json             mean / std / min / max of proprio[6:14] and of the actions
  proprio_stats.json            the same for all 15 proprio columns, written on first use
  annotations.json              {"train": {task: [phrases]}, "eval": {task: phrase}}
  text_cache_clip/              <sha256 of the CLIP prompt>.npz: hidden_states [77, 768],
                                attention_mask [77]
  validation/                   the held-out split, the same layout without statistics,
                                annotations or text cache (the folder's own are used)
```

- **Sessions** are named by their first global frame number. The files are memory-mapped:
  a split sits compressed in the page cache once, shared by all loader workers, and a frame
  costs one slice and one small decode.
- **Proprio**: 15 stored robot state, min-max normalized to [-1, 1].
- **Actions**: 7 numbers (CALVIN's relative actions: xyz, euler, gripper; DROID: Cartesian
  velocity + gripper), min-max normalized.
- **Invalid frames** (unreadable in the source) hold their nearest readable neighbour's
  data; no sample is anchored so that it would read one.
- **annotations.json**: `train` phrases are the paraphrases drawn in training
  (`data.paraphrase`); `eval` is the one phrase per task the rollout evaluation uses.

CALVIN's **labels** come from two sources:

- *official* (`source 0`): CALVIN's language windows, unchanged.
- *oracle* (`source 1`): the CALVIN task oracle replayed over every 64-frame window of the
  play data; each new execution it detects (not overlapping an official window of the same
  task) becomes one more labelled segment. It is stored with an empty `lang`: its
  instruction is drawn from the task's training phrases when the sample is made.

### 1.2 What a sample is

A sample (`EpisodeDataset.make_sample`) is anchored at a frame `t` of a segment:

| key | shape | content |
| --- | --- | --- |
| `video` | [3, 1, H, W] in [-1, 1] | the observation at `t`, augmented: main \| wrist side by side (`data.layout: pair`, 256 x 512) or main above wrist (`stack`, 512 x 256); `data.image_size` is the side of a view |
| `proprio` | [15] | the `data.proprio` columns of the robot state (default all 15; `null`: the stored [6:14]), normalized |
| `action` | [10, 7] | the chunk from `t` (`data.action_horizon`), normalized |
| `action_is_pad` | [10] bool | steps past the segment's end (they repeat the last action) |
| `text_hidden_states` | [77, 768] | CLIP states of the instruction, from the cache |
| `flow_pair` | [2, H, W, 3] uint8 | the un-jittered observations at `t` and `t + k` (`data.k`), from which the model computes the RAFT flow: the motion target |

The segment is the episode (`EpisodeDataset`) or, in CALVIN, the label's window, so `t + k`
and the action chunk stop at its last frame. A CALVIN anchor that no label covers takes its
whole session as the segment and the empty instruction `""`.

## 2. Preparing CALVIN

### Download the prepared folder

The CALVIN `task_ABC_D` folder that the steps below build is on the Hugging Face hub,
[nero1342/dawn_calvin_play](https://huggingface.co/datasets/nero1342/dawn_calvin_play) (79 GB:
147 training sessions of scenes A, B, C with 17,870 official + 8,234 oracle language windows,
the scene-D validation split, statistics, annotations and the CLIP text cache):

```bash
hf download nero1342/dawn_calvin_play --repo-type dataset --local-dir data/calvin_play_v2
```

`data/calvin_play_v2` is the configs' default `data.root`. Only the latent caches are not
included (step 4 below builds them, if a stage reads `data.latent_cache`). To build the
folder from the raw CALVIN release instead:

### Prepare oracle label (optional)
```bash
# 0. oracle labels: frame states, the oracle over every window, executions; re-run to
#    resume (a step whose file exists is skipped; `states`, `label`, `events` run one step)
scripts/sim_python.sh -m dawn.data.calvin.oracle all --raw <CALVIN>/task_ABC_D/training \
    --oracle <CALVIN>/oracle_labels --workers 60
```

### Prepare play dataset
```bash
# 1. training split: sessions, labels (official + oracle), global_stats.json, annotations.json
python -m dawn.data.calvin.prepare build --raw <CALVIN>/task_ABC_D/training \
    --oracle <CALVIN>/oracle_labels --out data/calvin_play_v2 --workers 48

# 2. validation split (official labels only)
python -m dawn.data.calvin.prepare build --raw <CALVIN>/task_ABC_D/validation \
    --out data/calvin_play_v2/validation

# 3. CLIP text cache of every instruction (GPU, minutes) -> data/calvin_play_v2/text_cache_clip
python -m dawn.scripts.encode_text --data data/calvin_play_v2

# 4. (optional) the expert's inputs as latents (observation + RAFT motion), one process
#    per GPU; a stage that trains the expert reads them with data.latent_cache=<this folder>
for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$r python -m dawn.scripts.encode_latents \
    --data data/calvin_play_v2 --out data/calvin_play_v2/latents_sdxl_pair256_k10 \
    --rank $r --world 4 & done; wait
```

## 3. Using it in a run

The `data` config group (`configs/data/`): `data=calvin_play` (default) or
`data=calvin_droid`; single keys as `data.root=...`.

```yaml
data:
  root: data/calvin_play_v2       # the data folder (its validation/ is validated on)
  dataset:                        # the class reading root, with its own options
    _target_: dawn.data.calvin.frame.CalvinFrameDataset
    _partial_: true
    labels: oracle                # official | oracle (official + the oracle's executions)
    sampling: pairs               # pairs | balanced | balanced_full | frame
    empty_frac: 0.0               # share of unlabelled anchors (instruction "")
    text_drop: 0.0                # probability of dropping a labelled sample's instruction
  extra: []                       # more data folders, trained together (section 4)
  latent_cache: null              # a folder of step 4, for the expert (root only, not with extra)
```

| `sampling` | an epoch is |
| --- | --- |
| `pairs` | every labelled (segment, anchor frame) pair once, plus `empty_frac` unlabelled anchors |
| `balanced` | a fixed draw spread evenly over the tasks |
| `balanced_full` | every labelled pair, the smaller tasks tiled up to the largest |
| `frame` | every valid frame once; unlabelled ones get `""` |

The defaults are "P1": official + oracle labels, no unlabelled frames. `labels: official`
is "P0" (the official windows only, the original DAWN recipe's samples); `empty_frac: 0.15`
with `text_drop: 0.1` is "P2".

Validation reads `<root>/validation` with the dataset's own labels and no augmentation
(`val.every: 0` turns it off).

## 4. Joint data: more folders

```yaml
data:
  extra:                          # = the option data=calvin_droid
    - root: data/droid_play
      dataset: {_target_: dawn.data.episode.EpisodeDataset, _partial_: true}
```

Each extra folder has **its own** dataset class (a bare path is read with `EpisodeDataset`),
`global_stats.json`, `annotations.json` and `text_cache_clip/`. The folders are concatenated
with `root` and sampled by size: an episodic folder contributes each frame once. The shared keys (`k`,
`layout`, `image_size`, ...) apply to every folder. A folder's `validation/` split is
validated too, with its class's held-out options, and logged as `eval_<folder name>/*`.

The DROID is packed from the DROID RLDS shards (`droid/1.0.1`) by `dawn/data/droid/prepare.py`. It needs numpy only (it reads the tfrecord and protobuf formats itself, no TensorFlow):

```bash
python -m dawn.data.droid.prepare build --shards /path/to/droid/1.0.1 \
    --episodes episodes.json --keep-ranges keep_ranges_1_0_1.json \
    --min-velocity 0.01 --min-gripper 0.01 --out data/droid_play_v2 --workers 32
python -m dawn.scripts.encode_text --data data/droid_play_v2
```

`episodes.json` is the list of episodes to take (`[{"episode_key", "shard"}, ...]`) and
`keep_ranges_1_0_1.json` is DROID's idle filter. Both are copied to `<out>/source/`, so
`build --out <out>` alone rebuilds the folder. For the validation split add
`--split validation --stats-from data/droid_play_v2`, write to `data/droid_play_v2_val`
and link it as `data/droid_play_v2/validation`. Any dataset written in this layout can be
added the same way.

**The latent cache's motion** is the flow from `t` to `min(t + k, session end)`, computed
once per frame without knowing the labels; the online target stops at the label window's end.
For the last `k` anchors of a window the two differ; the stage scripts compute the motion
online (no cache).
