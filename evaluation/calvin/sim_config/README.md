# CALVIN simulator config

`.hydra/merged_config.yaml` is the environment description that ships with the CALVIN
dataset (`task_*_D/validation/.hydra/merged_config.yaml`, MIT license, © the CALVIN authors):
the play-table scene of environment D (`calvin_scene_D`), the Franka robot and the cameras.
`calvin_env.envs.play_table_env.get_env(<this folder>)` builds the simulator from it; the
folder layout (a hidden `.hydra/` directory) is what that function expects.

It is the default of `python -m evaluation.calvin run --sim-config`. The absolute paths in
it (`save_dir`, `load_dir`) are the CALVIN authors' recording folders and are not read.
