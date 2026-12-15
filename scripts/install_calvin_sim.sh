#!/bin/bash
# The CALVIN simulator environment for `python -m evaluation.calvin run`: a CALVIN checkout
# (pinned) in third_party/calvin and a Python 3.9 environment in .venv-sim with calvin_env
# installed. Needs git and uv (and a C++ compiler if pybullet has no wheel for the platform).
# Re-running is safe.
#
#   scripts/install_calvin_sim.sh
#
# CALVIN_ROOT / SIM_VENV choose other locations (scripts/sim_python.sh reads the same two).
set -euo pipefail
cd "$(dirname "$0")/.."
CALVIN=${CALVIN_ROOT:-third_party/calvin}
VENV=${SIM_VENV:-.venv-sim}
COMMIT=fa03f01f19c65920e18cf37398a9ce859274af76      # mees/calvin; pins calvin_env and tacto

if [ ! -f "$CALVIN/calvin_env/tacto/setup.py" ]; then
  mkdir -p "$(dirname "$CALVIN")"
  [ -d "$CALVIN/.git" ] || git clone https://github.com/mees/calvin.git "$CALVIN"
  git -C "$CALVIN" checkout --quiet "$COMMIT"
  git -C "$CALVIN" submodule update --init --recursive
fi

[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.9
pip() { uv pip install --python "$VENV/bin/python" "$@"; }
pip "setuptools<81" wheel
pip "numpy==1.23.5" "pybullet==3.2.7" "hydra-core==1.1.1" "omegaconf==2.1.2" "gym==0.26.2" \
    "scipy==1.13.1" "pyyaml" "opencv-python-headless<4.11"
pip -e "$CALVIN/calvin_env/tacto" -e "$CALVIN/calvin_env"

"$VENV/bin/python" - <<'PY'
import calvin_env, hydra, numpy, pybullet
from calvin_env.envs.play_table_env import get_env
print("CALVIN simulator environment ready: python", __import__("sys").version.split()[0],
      "numpy", numpy.__version__, "hydra", hydra.__version__)
PY
