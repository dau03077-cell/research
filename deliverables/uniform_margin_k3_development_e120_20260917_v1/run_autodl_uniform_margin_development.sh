#!/usr/bin/env bash
# Explicit one-stage dispatch. No training when called without arguments.
set -euo pipefail
set -o noclobber
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUN_PYTHON=${RUN_PYTHON:-python}
WORK_ROOT=/root/autodl-tmp/WatermarkNN
CLEAN_ROOT="$WORK_ROOT/data/cifar-10-python/cifar-10-python"
TRAIN_ROOT="$WORK_ROOT/data/codeword_k3_s314159_train_v2"
QUERY_ROOT="$WORK_ROOT/data/codeword_k3_s314159_query_v2"
DECOY_ROOT="$WORK_ROOT/data/codeword_k3_s314159_decoy_v2"
MANIFEST="$TRAIN_ROOT/codeword_manifest.json"
M0="$WORK_ROOT/checkpoint/model_nowm_smoke.t7"
EXPERIMENT=codeword_k3_s314159_uniform_margin_development_e120_20260917_v1
EXPERIMENT_ROOT="$WORK_ROOT/runs/$EXPERIMENT"

case "${1:-preflight}" in
  preflight)
    "$RUN_PYTHON" -B preflight_uniform_margin.py \
      --work-root "$WORK_ROOT" --clean-root "$CLEAN_ROOT" --require-cuda
    exit 0 ;;
  1|2|3) STAGE=$1 ;;
  *) echo "Usage: bash run_autodl_uniform_margin_development.sh [preflight|1|2|3]" >&2; exit 2 ;;
esac
IDENTITY="id_$((STAGE - 1))"
RUN_NAME="${EXPERIMENT}_stage${STAGE}"
RUN_DIR="$EXPERIMENT_ROOT/stage$STAGE"
if [[ "$STAGE" == 1 ]]; then
  test ! -e "$EXPERIMENT_ROOT"
  mkdir -p -- "$WORK_ROOT/runs"
  mkdir -- "$EXPERIMENT_ROOT"
  BASE="$M0"
else
  test -d "$EXPERIMENT_ROOT"
  PREVIOUS=$((STAGE - 1))
  BASE="$EXPERIMENT_ROOT/stage$PREVIOUS/checkpoint/M_${PREVIOUS}_${EXPERIMENT}_stage${PREVIOUS}.t7"
fi
# Even empty or failed stage directories must never be reused.
mkdir -- "$RUN_DIR"
"$RUN_PYTHON" -B preflight_uniform_margin.py \
  --work-root "$WORK_ROOT" --clean-root "$CLEAN_ROOT" --require-cuda \
  --out "$RUN_DIR/preflight.json" 2>&1 | tee "$RUN_DIR/preflight.console.log"
"$RUN_PYTHON" -B audit_uniform_margin_development.py \
  --mode parent --stage "$STAGE" --project-root "$WORK_ROOT" --experiment-root "$EXPERIMENT_ROOT" \
  --out "$RUN_DIR/parent_audit.json" 2>&1 | tee "$RUN_DIR/parent_audit.console.log"
"$RUN_PYTHON" -B -m pip freeze > "$RUN_DIR/environment.txt"

"$RUN_PYTHON" -B train_codeword.py \
  --base-checkpoint "$BASE" --manifest "$MANIFEST" \
  --train-root "$TRAIN_ROOT" --query-root "$QUERY_ROOT" --decoy-root "$DECOY_ROOT" \
  --dataset cifar10 --train-db-path "$CLEAN_ROOT" --test-db-path "$CLEAN_ROOT" \
  --stage "$STAGE" --identity "$IDENTITY" --stage-epochs 120 --seed 314159 \
  --lr 0.0001 --batch-size 100 --wm-budget 1000 --samples-per-position 200 \
  --replay-mode uniform --margin-weight 0.5 --margin 1.0 --device cuda \
  --save-dir "$RUN_DIR/checkpoint" --log-dir "$RUN_DIR/log" --results-dir "$RUN_DIR/ledger" \
  --runname "$RUN_NAME" --require-new-output-dirs 2>&1 | tee "$RUN_DIR/train.console.log"

# Verify final checkpoint/ledger before running evaluation.
"$RUN_PYTHON" -B audit_uniform_margin_development.py \
  --mode trained --stage "$STAGE" --project-root "$WORK_ROOT" --experiment-root "$EXPERIMENT_ROOT" \
  --out "$RUN_DIR/training_check.json" 2>&1 | tee "$RUN_DIR/training_check.console.log"

"$RUN_PYTHON" -B eval_codeword.py \
  --m0-checkpoint "$M0" --checkpoint "$RUN_DIR/checkpoint/M_${STAGE}_${RUN_NAME}.t7" \
  --manifest "$MANIFEST" --stage "$STAGE" --query-root "$QUERY_ROOT" --decoy-root "$DECOY_ROOT" \
  --train-db-path "$CLEAN_ROOT" --test-db-path "$CLEAN_ROOT" \
  --batch-size 100 --samples-per-position 200 --membership-fpr 0.05 \
  --epoch 120 --seed 314159 --runname "${RUN_NAME}_eval" \
  --out-dir "$RUN_DIR/evaluation" --require-new-output-dir 2>&1 | tee "$RUN_DIR/eval.console.log"

"$RUN_PYTHON" -B audit_uniform_margin_development.py \
  --mode check --stage "$STAGE" --project-root "$WORK_ROOT" --experiment-root "$EXPERIMENT_ROOT" \
  --out "$RUN_DIR/stage_check.json" 2>&1 | tee "$RUN_DIR/stage_check.console.log"
