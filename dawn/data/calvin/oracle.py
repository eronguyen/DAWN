"""CALVIN's oracle labels ("P1"): the task oracle replayed over the play sessions of a raw
CALVIN split, giving labelled windows the official annotation does not have. Three steps,
each writing one file into the oracle folder that `prepare.py build --oracle` reads; `all`
runs them in order, skipping a step whose file exists (re-run to resume):

    scripts/sim_python.sh -m dawn.data.calvin.oracle all --raw <CALVIN>/task_ABC_D/training \
        --oracle <dir> --workers 60

    python -m dawn.data.calvin.oracle states --raw <CALVIN>/task_ABC_D/training --oracle <dir>
    scripts/sim_python.sh -m dawn.data.calvin.oracle label --raw ... --oracle <dir> --workers 60
    python -m dawn.data.calvin.oracle events --raw ... --oracle <dir>

    states   states_training.npz  robot_obs / scene_obs of every frame (numpy only; an
                                  unreadable frame is NaN and listed in bad_ids)
    label    oracle_training.npz  every 64-frame window [s, s + 63] of a session, checked by
                                  the task oracle in the simulator (the CALVIN environment:
                                  scripts/install_calvin_sim.sh), the same rule as CALVIN's
                                  automatic annotator but dense and deterministic:
                                    p     = 16..31, drawn with seed s
                                    tasks = oracle(frame s + p, frame s + 63); keep if exactly one
                                    reject if that task already completes between s + p and s + 48
                                    label = (s, s + 64) if the task completes from s and nothing
                                            completes from s to s + 32, else (s + p, s + 64)
    events   events_training.npz  the hits of a task merged into executions (overlapping
                                  windows); `is_new`: an execution no official window touches.
                                  Prints how many official windows the oracle reproduces.

The environment is the split's (`.hydra/merged_config.yaml`, else
evaluation/calvin/sim_config's) with each session's scene (`scene_info.npy`; the
validation split, without one, is scene D); the oracle's tasks are evaluation/calvin/tasks.yaml.
Runs under the simulator's Python (3.9): numpy, plus calvin_env and hydra for `label`.
"""

import argparse
import os
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "evaluation/calvin/tasks.yaml"
SIM_CONFIG = ROOT / "evaluation/calvin/sim_config/.hydra/merged_config.yaml"
SCENES = ROOT / "third_party/calvin/calvin_env/conf/scene"
FILES = {"states": "states_training.npz", "oracle": "oracle_training.npz",
         "events": "events_training.npz"}
SEQ = 64          # window length
CHUNK = 6000      # window starts per job


def safe_npy(path):
    """Load an object .npy (CALVIN's annotation dicts) admitting only numpy types."""
    allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"blocked {module}.{name}")

    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        _, _, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                       else np.lib.format.read_array_header_2_0(f))
        if not dtype.hasobject:
            f.seek(0)
            return np.lib.format.read_array(f, allow_pickle=False)
        value = Unpickler(f).load()
    return value.item() if isinstance(value, np.ndarray) and value.shape == () else value


# ----------------------------------------------------------------------------- states
def _read_states(job):
    raw, ids = job
    import zipfile

    robot, scene = np.full((len(ids), 15), np.nan), np.full((len(ids), 24), np.nan)
    bad = []
    for k, frame in enumerate(ids):
        try:
            with zipfile.ZipFile(os.path.join(raw, f"episode_{frame:07d}.npz")) as zf:
                for name, out in (("robot_obs", robot), ("scene_obs", scene)):
                    with zf.open(name + ".npy") as f:
                        out[k] = np.lib.format.read_array(f, allow_pickle=False)
        except Exception as error:    # unreadable frame: NaN, reported
            bad.append((int(frame), repr(error)))
    return robot, scene, bad


def states(raw, out, workers=48):
    ids = np.array(sorted(int(e.name[8:15]) for e in os.scandir(raw)
                          if e.name.startswith("episode_") and e.name.endswith(".npz")))
    jobs = [(str(raw), chunk) for chunk in np.array_split(ids, max(1, len(ids) // 2000))]
    with Pool(workers) as pool:
        parts = pool.map(_read_states, jobs, chunksize=1)
    bad = [b for _, _, chunk in parts for b in chunk]
    np.savez(out, frame_ids=ids, robot_obs=np.concatenate([r for r, _, _ in parts]),
             scene_obs=np.concatenate([s for _, s, _ in parts]),
             bad_ids=np.array([b[0] for b in bad], np.int64))
    print(f"{raw}: {len(ids)} frames, {len(bad)} unreadable -> {out}", flush=True)
    for b in bad:
        print("  BAD", *b)


# ----------------------------------------------------------------------------- label
_ENV, _TASKS, _CONFIG = {}, None, None


def _setup(env_config):
    global _CONFIG
    _CONFIG = str(env_config)


def environment(scene):
    if scene not in _ENV:
        import hydra
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(_CONFIG)
        if scene != "recorded":
            cfg.scene = OmegaConf.load(SCENES / f"{scene}.yaml")
        cfg.cameras = {}
        cfg.env.use_egl = False
        _ENV[scene] = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False,
                                              use_scene_info=True)
    return _ENV[scene]


def oracle_tasks():
    global _TASKS
    if _TASKS is None:
        import hydra
        from omegaconf import OmegaConf

        _TASKS = hydra.utils.instantiate(OmegaConf.load(TASKS))
    return _TASKS


def window_label(infos, s, tasks):
    """The rule of the module docstring for the window starting at s: (start, end, task id,
    s), None (no single task), or "missing" (an unreadable frame among the five read)."""
    p = int(np.random.default_rng(s).integers(16, 32))
    need = [s, s + p, s + 32, s + SEQ - 16, s + SEQ - 1]
    if any(infos[i] is None for i in need):
        return "missing"
    start, mid, mid2, close, goal = (infos[i] for i in need)
    found = tasks.get_task_info(mid, goal)
    if len(found) != 1 or len(tasks.get_task_info_for_set(mid, close, found)):
        return None
    if len(tasks.get_task_info_for_set(start, goal, found)) and not len(tasks.get_task_info(start, mid2)):
        first = s
    else:
        first = s + p
    return (first, s + SEQ, tasks.task_to_id[next(iter(found))], s)


def _label_job(job):
    scene, lo, s_lo, s_hi, robot, scene_obs = job
    env, tasks = environment(scene), oracle_tasks()
    infos = {}
    for k in range(len(robot)):
        if np.isnan(robot[k]).any() or np.isnan(scene_obs[k]).any():
            infos[lo + k] = None
            continue
        env.reset(robot_obs=robot[k], scene_obs=scene_obs[k])
        infos[lo + k] = env.get_info()
    hits, missing = [], 0
    for s in range(s_lo, s_hi):
        hit = window_label(infos, s, tasks)
        if hit == "missing":
            missing += 1
        elif hit is not None:
            hits.append(hit)
    return hits, missing


def split_layout(raw):
    """Sessions [(start, end)] and the scene of a frame (scene_info.npy; none: scene D)."""
    raw = Path(raw)
    sessions = np.asarray(safe_npy(raw / "ep_start_end_ids.npy")).reshape(-1, 2)
    path = raw / "scene_info.npy"
    info = safe_npy(path) if path.exists() else None

    def scene_of(frame):
        if info is None:
            return "calvin_scene_D"
        for name, (a, b) in info.items():
            if int(a) <= frame <= int(b):
                return str(name)
        raise ValueError(f"frame {frame} is in no scene of {path}")

    return [(int(a), int(b)) for a, b in sessions], scene_of


def label_jobs(sessions, scene_of, frame_ids, robot, scene_obs, scenes="per_scene"):
    row = {int(f): i for i, f in enumerate(frame_ids)}
    jobs = []
    for a, b in sessions:
        scene = "recorded" if scenes == "recorded" else scene_of(a)
        if scenes != "recorded" and scene != scene_of(b):
            raise ValueError(f"session {a}-{b} spans two scenes")
        last = b - (SEQ - 1)
        for c0 in range(a, last + 1, CHUNK):
            c1 = min(c0 + CHUNK, last + 1)
            lo, hi = row[c0], row[c1 - 1 + SEQ - 1] + 1
            if hi - lo != (c1 - 1 + SEQ - 1) - c0 + 1:
                raise ValueError(f"frame ids of session {a}-{b} are not contiguous")
            jobs.append((scene, c0, c0, c1, robot[lo:hi], scene_obs[lo:hi]))
    return jobs


def label(raw, states_path, out, workers=60, scenes="per_scene", env_config=None, sessions=None):
    """Write the oracle hits of every window (of `sessions`, default the split's)."""
    data = np.load(states_path)
    split_sessions, scene_of = split_layout(raw)
    sessions = split_sessions if sessions is None else sessions
    env_config = Path(env_config or (Path(raw) / ".hydra/merged_config.yaml"))
    if not env_config.exists():
        env_config = SIM_CONFIG
    jobs = label_jobs(sessions, scene_of, data["frame_ids"], data["robot_obs"], data["scene_obs"], scenes)
    print(f"{len(sessions)} sessions, {len(jobs)} jobs, "
          f"{sum(j[3] - j[2] for j in jobs):,} windows ({env_config})", flush=True)
    hits, missing = [], 0
    with Pool(workers, initializer=_setup, initargs=(env_config,)) as pool:
        for i, (found, skipped) in enumerate(pool.imap_unordered(_label_job, jobs, chunksize=1)):
            hits += found
            missing += skipped
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {i + 1}/{len(jobs)} jobs, {len(hits):,} hits", flush=True)
    hits = np.array(sorted(hits), dtype=np.int64).reshape(-1, 4)
    _setup(env_config)
    tasks = oracle_tasks()
    names = np.array([tasks.id_to_task[i] for i in range(tasks.num_tasks)])
    np.savez(out, indx=hits[:, :2], task_id=hits[:, 2], window_start=hits[:, 3], task_names=names)
    print(f"{len(hits):,} labelled windows, {missing} windows skipped (unreadable frames) -> {out}",
          flush=True)
    return hits, names


# ----------------------------------------------------------------------------- events
def merge_events(indx, task):
    """Hits of the same task whose ranges overlap -> executions [(start, end, task)], sorted."""
    by_task = defaultdict(list)
    for (a, b), t in zip(indx, task):
        by_task[t].append((int(a), int(b)))
    events = []
    for t, ranges in by_task.items():
        ranges = sorted(ranges)
        start, end = ranges[0]
        for a, b in ranges[1:]:
            if a <= end:
                end = max(end, b)
            else:
                events.append((start, end, t))
                start, end = a, b
        events.append((start, end, t))
    return sorted(events)


def events(raw, oracle_path, out):
    """Executions of the oracle hits, marked new where no official window touches them; and
    how well the oracle reproduces the official windows."""
    annotation = safe_npy(Path(raw) / "lang_annotations" / "auto_lang_ann.npy")
    official = np.asarray(annotation["info"]["indx"]).reshape(-1, 2)
    official_task = [str(t) for t in annotation["language"]["task"]]
    hits = np.load(oracle_path)
    names = [str(t) for t in hits["task_names"]]
    indx, task = hits["indx"], [names[i] for i in hits["task_id"]]
    found = merge_events(indx, task)
    ev = np.array([(a, b) for a, b, _ in found], np.int64).reshape(-1, 2)
    size = int(max(official.max(initial=0), ev.max(initial=0))) + 2
    covered = np.zeros(size, bool)
    for a, b in official:
        covered[a:b + 1] = True
    new = np.array([not covered[a:b + 1].any() for a, b in ev], bool)
    np.savez(out, indx=ev, task=np.array([t for _, _, t in found]), is_new=new)

    # recall: official windows whose task the oracle finds on >= half of the window
    by_task = defaultdict(list)
    for (a, b), t in zip(indx, task):
        by_task[t].append((a, b))
    by_task = {t: np.array(v) for t, v in by_task.items()}
    recalled = 0
    for (a, b), t in zip(official, official_task):
        v = by_task.get(t)
        if v is not None and ((np.minimum(v[:, 1], b) - np.maximum(v[:, 0], a)) >= 0.5 * (b - a)).any():
            recalled += 1
    print(f"{len(indx):,} hits -> {len(ev):,} executions, {int(new.sum()):,} new (no official "
          f"window); official windows recalled (same task, >= 50% overlap): {recalled:,} / "
          f"{len(official):,} ({recalled / max(1, len(official)):.1%}) -> {out}", flush=True)
    counts, fresh = Counter(t for _, _, t in found), Counter(t for (_, _, t), n in zip(found, new) if n)
    for t in sorted(counts, key=lambda t: -counts[t]):
        print(f"  {t:<28}{counts[t]:>8,} executions{fresh[t]:>8,} new")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["all", "states", "label", "events"],
                        help="all: the three in order, each skipped if its file exists")
    parser.add_argument("--raw", type=Path, required=True, help="a raw CALVIN split (training)")
    parser.add_argument("--oracle", type=Path, required=True, help="the oracle folder (written)")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--scenes", choices=["per_scene", "recorded"], default="per_scene",
                        help="per_scene: each session's scene (scene_info.npy); recorded: the "
                             "environment config's scene only")
    parser.add_argument("--env-config", type=Path, default=None,
                        help="default <raw>/.hydra/merged_config.yaml, else the evaluation's")
    args = parser.parse_args(argv)
    args.oracle.mkdir(parents=True, exist_ok=True)
    path = {name: args.oracle / file for name, file in FILES.items()}
    steps = {"states": lambda: states(args.raw, path["states"], args.workers),
             "label": lambda: label(args.raw, path["states"], path["oracle"], args.workers,
                                    args.scenes, args.env_config),
             "events": lambda: events(args.raw, path["oracle"], path["events"])}
    if args.command != "all":
        return steps[args.command]()
    for name, step in steps.items():
        out = path["oracle" if name == "label" else name]
        if out.exists():
            print(f"{name}: {out} exists, skipped", flush=True)
            continue
        print(f"{name} -> {out}", flush=True)
        step()
    print(f"oracle labels in {args.oracle}: python -m dawn.data.calvin.prepare build --raw "
          f"{args.raw} --oracle {args.oracle} --out ...", flush=True)


if __name__ == "__main__":
    sys.exit(main())
