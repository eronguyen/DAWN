#!/bin/bash
# Stage 3: the joint expert (stage=expert_ft) on CALVIN ABC, finetuned from a stage-2 export
# (scripts/train_stage2.sh): per sample no motion (15%), the clean RAFT motion (35%), the frozen
# director's motion sampled online with 4 DDIM steps (40%), tagged by source, and the RAFT
# motion partly noised (10%) (configs/stage/expert_ft.yaml).
#
#   scripts/train_stage3.sh [OUTPUT] [key=value ...]          re-running resumes OUTPUT
#   (OUTPUT default: outputs/expert_ft_$EXPERT)
#
# The recipe is stage 2's (all 15 proprio columns and desk recolour 0.5 by default, 4 GPUs x 64, lr 1e-4 after
# 500 warm-up updates, EMA 0.999, torch.compile max-autotune, an export every 2.5k) for 10k
# updates, from INIT: an export whose director and expert are both loaded (init=; its director
# is the one stage 2 read, frozen).
#
#   INIT      default: the EXPERT stage-2 run at 10k (outputs/expert_${EXPERT}/exports/step_010000,
#             scripts/train_stage2.sh)
#   EXPERT    edp (default) | smile: must match INIT's expert (checked)
#   DATA, GPUS, COMPILE_MODE, PY: as scripts/train_stage2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
EXPERT=${EXPERT:-edp}
DATA=${DATA:-data/calvin_play_v2}
INIT=${INIT:-outputs/expert_${EXPERT}/exports/step_010000}
OUTPUT=outputs/expert_ft_${EXPERT}
if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then OUTPUT=$1; shift; fi
[ -f "$INIT/model.pth" ] || { echo "train_stage3.sh: no export at $INIT" >&2; exit 1; }
export PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
# the export's expert must be EXPERT's (load_export would let an EDP expert into a SMILE one)
declare -A TARGET=([edp]=EnhancedDiffusionPolicy [smile]=SmileActionExpert)
[ -n "${TARGET[$EXPERT]:-}" ] || { echo "train_stage3.sh: EXPERT must be edp or smile, got $EXPERT" >&2; exit 1; }
FOUND=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["expert"]["_target_"].rsplit(".", 1)[-1])' "$INIT/config.json")
[ "$FOUND" = "${TARGET[$EXPERT]}" ] || { echo "train_stage3.sh: $INIT has a $FOUND expert, EXPERT=$EXPERT needs ${TARGET[$EXPERT]}" >&2; exit 1; }
export GPUS=${GPUS:-0,1,2,3}

exec scripts/train.sh "$OUTPUT" stage=expert_ft model/expert="$EXPERT" \
    data.root="$DATA" init="$INIT" \
    train.batch_size=64 train.max_steps=10000 train.lr=1e-4 train.warmup=500 \
    train.ema_decay=0.999 train.save_every=2500 val.at_start=true \
    train.compile=true train.compile_mode="${COMPILE_MODE:-max-autotune-no-cudagraphs}" "$@"
