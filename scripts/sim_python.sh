#!/bin/bash
# The Python of the CALVIN simulator: the default of `python -m evaluation.calvin run
# --sim-python`. By default the environment made by scripts/install_calvin_sim.sh
# (.venv-sim, calvin_env installed in it).
#
# SIM_PYTHON: another interpreter (e.g. an existing conda env's). CALVIN_ROOT: a CALVIN
# checkout to put on PYTHONPATH, for an interpreter without calvin_env installed.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON=${SIM_PYTHON:-$ROOT/${SIM_VENV:-.venv-sim}/bin/python}
if [ ! -x "$PYTHON" ]; then
  echo "sim_python.sh: no simulator Python at $PYTHON: run scripts/install_calvin_sim.sh, or set SIM_PYTHON" >&2
  exit 1
fi
if [ -n "${CALVIN_ROOT:-}" ]; then
  export PYTHONPATH="$CALVIN_ROOT/calvin_env:$CALVIN_ROOT/calvin_env/tacto:$CALVIN_ROOT/calvin_models${PYTHONPATH:+:$PYTHONPATH}"
fi
exec "$PYTHON" "$@"
