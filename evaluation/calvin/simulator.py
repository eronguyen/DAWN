"""The simulator side (runs in `--sim-python`, the environment with `calvin_env`): one
process per lane owns the CALVIN env for all of the lane's chains. It sends each observation
to the lane, steps the returned action chunk, and reports per subtask and per chain.

    python -m evaluation.calvin.simulator SOCKET SPEC_JSON     (started by lane.py)
"""

import contextlib
import json
import sys
import traceback
from multiprocessing.connection import Client

import numpy as np

from evaluation.calvin.common import HERE, action_seed, pack, unpack

INITIAL_ROBOT_OBS = (
    0.02586889, -0.2313129, 0.5712808, 3.09045411, -0.02908596, 1.50013585, 0.07999963,
    -1.21779124, 1.03987629, 2.11978254, -2.34205014, -0.87015899, 1.64119093, 0.55344928, 1.0,
)


@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def fnv1_32(text):
    """`pyhash.fnv1_32()(text)`, which CALVIN seeds a chain's initial scene with: FNV-1 from 0
    over the UTF-16 bytes (checked against pyhash on the 1,000 chains). pyhash itself no
    longer builds with current compilers."""
    value = 0
    for byte in text.encode("utf-16-le"):
        value = ((value * 0x01000193) & 0xFFFFFFFF) ^ byte
    return value


def initial_state_observation(initial_condition):
    """CALVIN's `get_env_state_for_initial_condition` (deterministic per condition)."""
    block_rot_z_range = (np.pi / 2 - np.pi / 8, np.pi / 2 + np.pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    seed = fnv1_32(str(initial_condition.values()))
    with temp_seed(seed):
        np.random.shuffle(block_table)
        scene_obs = np.zeros(24)
        if initial_condition["slider"] == "left":
            scene_obs[0] = 0.28
        if initial_condition["drawer"] == "open":
            scene_obs[1] = 0.22
        if initial_condition["lightbulb"] == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = initial_condition["lightbulb"]
        scene_obs[5] = initial_condition["led"]
        if initial_condition["red_block"] == "slider_right":
            scene_obs[6:9] = block_slider_right
        elif initial_condition["red_block"] == "slider_left":
            scene_obs[6:9] = block_slider_left
        else:
            scene_obs[6:9] = block_table[0]
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        if initial_condition["blue_block"] == "slider_right":
            scene_obs[12:15] = block_slider_right
        elif initial_condition["blue_block"] == "slider_left":
            scene_obs[12:15] = block_slider_left
        elif initial_condition["red_block"] == "table":
            scene_obs[12:15] = block_table[1]
        else:
            scene_obs[12:15] = block_table[0]
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        if initial_condition["pink_block"] == "slider_right":
            scene_obs[18:21] = block_slider_right
        elif initial_condition["pink_block"] == "slider_left":
            scene_obs[18:21] = block_slider_left
        else:
            scene_obs[18:21] = block_table[1]
        scene_obs[23] = np.random.uniform(*block_rot_z_range)
    return np.array(INITIAL_ROBOT_OBS), scene_obs


class SimAction(np.ndarray):
    """Works with stock calvin_env and with forks whose robot calls `action.numpy()`."""

    def numpy(self):
        return np.array(self, dtype=np.float64)


def worker(socket, spec_json):
    """Runs in the simulator environment: owns the CALVIN env for all chains of one lane."""
    spec = json.loads(spec_json)
    dense = spec.get("dense", False)   # recorded chains: every step's observation
    with Client(socket, family="AF_UNIX") as conn:
        try:
            import hydra
            import yaml
            from calvin_env.envs.play_table_env import get_env
            from omegaconf import OmegaConf

            from evaluation.calvin.sequences import get_sequences

            annotations = yaml.safe_load((HERE / "annotations.yaml").read_text())
            oracle = hydra.utils.instantiate(OmegaConf.load(HERE / "tasks.yaml"))
            if spec.get("tasks"):
                # only episodes whose first task is in the filter, from a fixed (seeded) pool
                wanted, pool = set(spec["tasks"]), spec["num_sequences"]
                while True:
                    pool *= 4
                    sequences = [s for s in get_sequences(pool, num_workers=8,
                                                          seq_len=spec["sequence_length"])
                                 if s[1][0] in wanted]
                    if len(sequences) >= spec["num_sequences"] or pool > 2_000_000:
                        break
            else:
                sequences = get_sequences(spec["num_sequences"], num_workers=8,
                                          seq_len=spec["sequence_length"])
            # Only the two RGB cameras are rendered (this also skips the tactile sensor).
            env = get_env(spec["sim_config"], show_gui=False,
                          obs_space={"rgb_obs": ["rgb_static", "rgb_gripper"], "depth_obs": []})
            for chain in spec["chains"]:
                initial_state, tasks = sequences[chain]
                robot_obs, scene_obs = initial_state_observation(initial_state)
                env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
                completed, steps = 0, []
                for index, task in enumerate(tasks):
                    instruction = annotations[task][0]
                    obs = env.get_obs()
                    start_info = env.get_info()
                    success, chunk, seen = False, [], set()
                    for step in range(spec["ep_len"]):
                        if not chunk:
                            conn.send(("observation", pack(obs["rgb_obs"]["rgb_static"]),
                                       pack(obs["rgb_obs"]["rgb_gripper"]),
                                       pack(np.asarray(obs["robot_obs"], np.float64)),
                                       instruction, action_seed(chain, index, step)))
                            if not conn.poll(600):
                                raise TimeoutError("Policy response timeout")
                            kind, actions = conn.recv()
                            if kind != "action":
                                raise RuntimeError("Expected policy action")
                            chunk = list(unpack(actions).astype(np.float64))[: spec["replan_steps"]]
                        elif dense and chain < spec["record"]:
                            # the steps between policy calls (the call's own frame is its input)
                            conn.send(("frame", chain, instruction,
                                       pack(obs["rgb_obs"]["rgb_static"]),
                                       pack(obs["rgb_obs"]["rgb_gripper"])))
                        obs, _, _, info = env.step(chunk.pop(0).copy().view(SimAction))
                        if oracle.get_task_info_for_set(start_info, info, {task}):
                            success = True
                            steps.append(step + 1)
                            break
                        seen |= oracle.get_task_info(start_info, info)
                    if not success:
                        steps.append(spec["ep_len"])
                        # what the robot achieved instead: at any step, and at the time limit
                        instead = {"any_step": sorted(seen),
                                   "at_end": sorted(oracle.get_task_info(start_info, info))}
                    # final observation of the subtask, for the recorded videos
                    conn.send(("subtask_end", chain, index, success, instruction,
                               pack(obs["rgb_obs"]["rgb_static"]),
                               pack(obs["rgb_obs"]["rgb_gripper"])))
                    if not success:
                        break
                    completed += 1
                result = {"completed": completed, "tasks": list(tasks), "steps": steps}
                if completed < len(tasks):
                    result["failed_instead"] = instead
                conn.send(("result", chain, result))
            conn.send(("done",))
        except Exception:
            conn.send(("error", traceback.format_exc()))
            raise

if __name__ == "__main__":
    worker(*sys.argv[1:])
