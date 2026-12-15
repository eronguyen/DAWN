#!/bin/bash
# Evaluate a DAWN export on CALVIN (1000 chains, ABC -> D) on the GPUs in $GPUS, then write
# its videos. Re-running resumes; results land in <run>/eval-<export> (or --output).
#
#   scripts/eval.sh EXPORT [option ...]          (python -m evaluation.calvin run --help)
#
#   scripts/eval.sh outputs/smile_joint/exports/step_005000
#   GPUS=0 LANES=1 scripts/eval.sh outputs/smile_joint/exports/step_005000 --num-sequences 4
#   scripts/eval.sh outputs/smile_joint/exports/step_005000 --director-steps 5 --output outputs/smile_joint/eval-ds5
#
# GPUS (default 0,1,2,3) and LANES (simulator lanes per GPU, default 2) set the parallelism;
# RECORD=N records the first N chains as videos, one frame per policy call (3 fps; add
# --dense for every simulator step, 30 fps). Options after EXPORT
# go to the evaluation (--director-steps, --motion-level, --guidance, --replan-steps, ...,
# which override the export's config.json). The simulator runs in .venv-sim
# (scripts/install_calvin_sim.sh; SIM_PYTHON for another interpreter, see sim_python.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
EXPORT=${1:?usage: $0 EXPORT [option ...]}; shift
GPUS=${GPUS:-0,1,2,3}
LANES=${LANES:-2}
RECORD=${RECORD:-0}
PY=${PY:-python}
[ -f "$EXPORT/config.json" ] || { echo "eval.sh: $EXPORT is not an export (no config.json)" >&2; exit 1; }
EXPORT=${EXPORT%/}

# the evaluation's default folder (<run>/eval-<export>[-N]) unless --output is given
OUTPUT="" SEQUENCES=1000
ARGS=("$@")
for i in "${!ARGS[@]}"; do
  case "${ARGS[$i]}" in
    --output) OUTPUT=${ARGS[$((i + 1))]} ;;
    --output=*) OUTPUT=${ARGS[$i]#--output=} ;;
    --num-sequences) SEQUENCES=${ARGS[$((i + 1))]} ;;
    --num-sequences=*) SEQUENCES=${ARGS[$i]#--num-sequences=} ;;
  esac
done
if [ -z "$OUTPUT" ]; then
  OUTPUT="$(dirname "$(dirname "$EXPORT")")/eval-$(basename "$EXPORT")"
  if [ "$SEQUENCES" != 1000 ]; then OUTPUT="$OUTPUT-$SEQUENCES"; fi
fi

mkdir -p "$OUTPUT"
OMP_NUM_THREADS=4 "$PY" -m evaluation.calvin run --checkpoint "$EXPORT" --output "$OUTPUT" \
  --gpus "$GPUS" --lanes-per-gpu "$LANES" --record "$RECORD" "$@" 2>&1 | tee -a "$OUTPUT/eval.log"
if [ "$RECORD" -gt 0 ]; then
  "$PY" -m evaluation.calvin.videos "$OUTPUT" 2>&1 | tee -a "$OUTPUT/eval.log"
fi
