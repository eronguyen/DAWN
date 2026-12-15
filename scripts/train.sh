#!/bin/bash
# Launch DAWN training on the GPUs in $GPUS (one process each). Re-running resumes.
#
#   scripts/train.sh OUTPUT [group=option ...] [key=value ...]     (configs/config.yaml)
#
#   scripts/train.sh outputs/director                                  # stage 1: the motion director
#   scripts/train.sh outputs/expert stage=expert                          # stage 2: the action expert
#   PROBE=30 scripts/train.sh outputs/_probe stage=expert              # 30 updates, peak memory
#
# GPUS (default 0,1,2,3), BATCH (per GPU per pass, default from the config) and GLOBAL
# (samples per update; ACCUM = GLOBAL / (GPUs x BATCH)) override the config. Output goes to
# OUTPUT/train.log too (appended on resume). WARM=<play folder> reads its packed frames into the page cache first
# (~12 s for 74 GB); not needed with data.latent_cache.
set -euo pipefail
cd "$(dirname "$0")/.."
OUTPUT=${1:?usage: $0 OUTPUT [group=option ...] [key=value ...]}; shift
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(tr -cd , <<<"$GPUS" | wc -c) + 1 ))
PY=${PY:-python}
EXTRA=()
if [ -n "${GLOBAL:-}" ]; then
  if [ -z "${BATCH:-}" ] || (( GLOBAL % (NPROC * BATCH) )); then
    echo "train.sh: GLOBAL=$GLOBAL needs BATCH, and must be a multiple of GPUs ($NPROC) x BATCH" >&2
    exit 1
  fi
  EXTRA+=("train.accum=$(( GLOBAL / (NPROC * BATCH) ))")
fi
if [ -n "${BATCH:-}" ]; then EXTRA+=("train.batch_size=$BATCH"); fi
if [ -n "${PROBE:-}" ]; then EXTRA+=("probe=$PROBE"); fi
if [ -n "${WARM:-}" ] && [ -d "$WARM/sessions" ]; then
  cat "$WARM"/sessions/*.static.jpg "$WARM"/sessions/*.gripper.jpg > /dev/null
fi
mkdir -p "$OUTPUT"
# rich's colours in a terminal (it sees a pipe: tee); OUTPUT/train.log stays plain text
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then export FORCE_COLOR=1; fi
CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=8 "$PY" -m torch.distributed.run --standalone \
  --nproc-per-node="$NPROC" train.py "$OUTPUT" "$@" "${EXTRA[@]}" \
  2>&1 | tee >(sed -u 's/\x1b\[[0-9;]*[A-Za-z]//g' >> "$OUTPUT/train.log")
