#!/bin/bash
# Stage 2: the action expert (stage=expert) on CALVIN ABC, reading the RAFT motion latent with
# motion dropout: 15% of the samples get no motion (t = 999), 85% the clean motion. The
# director is not trained on; validation's _pred metrics sample it.
#
#   DIRECTOR=EXPORT scripts/train_stage2.sh [OUTPUT] [key=value ...]   re-running resumes OUTPUT
#   (OUTPUT default: outputs/expert_$EXPERT)
#
# The recipe: EDP expert (EXPERT=smile: SMILE), all 15 proprio columns of robot_obs and desk
# recolour 0.5 (the data defaults; + the default crops / colour jitter / wrist dropout; VAE and RAFT run online
# on the augmented views, no latent cache), 4 GPUs x 64, 20k updates, lr 1e-4 after 500
# warm-up updates, EMA 0.999 (warmed up), torch.compile max-autotune (~3 min to compile;
# 1.7x faster than eager), an export every 2.5k updates. Log: OUTPUT/train.log.
#
#   DATA      the play folder (default: CALVIN ABC, data/calvin_play_v2; docs/dataset.md)
#   DIRECTOR  (required) an export whose director is loaded (init_director): stage 1's
#             (outputs/director/exports/step_N) or a released checkpoint's. Stage 2 does not
#             train it; only the _pred validation metrics read it here (stage 3 keeps it).
#   EXPERT    edp (default) | smile
#   GPUS      default 0,1,2,3
#   COMPILE_MODE  max-autotune-no-cudagraphs (default) | default (compiles in ~1 min, 1.4x)
#   PY        the python (default: .venv/bin/python if there is one, else `python`)
#
# Stage 3 from its export: stage=expert_ft init_expert=OUTPUT/exports/step_020000
# (configs/stage/expert_ft.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
EXPERT=${EXPERT:-edp}
DATA=${DATA:-data/calvin_play_v2}
DIRECTOR=${DIRECTOR:?"set DIRECTOR to an export with the motion director (e.g. outputs/director/exports/step_050000)"}
OUTPUT=outputs/expert_${EXPERT}
if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then OUTPUT=$1; shift; fi
export PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
export GPUS=${GPUS:-0,1,2,3}

exec scripts/train.sh "$OUTPUT" stage=expert model/expert="$EXPERT" \
    data.root="$DATA" init_director="$DIRECTOR" \
    train.batch_size=64 train.max_steps=20000 train.lr=1e-4 train.warmup=500 \
    train.ema_decay=0.999 train.save_every=2500 val.at_start=true \
    train.compile=true train.compile_mode="${COMPILE_MODE:-max-autotune-no-cudagraphs}" "$@"
