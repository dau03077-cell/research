#!/usr/bin/env bash
# Default is read-only preflight. Training happens only with the explicit run argument.
set -euo pipefail
set -o noclobber
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUN_PYTHON=${RUN_PYTHON:-python}
WORK_ROOT=/root/autodl-tmp/controlled_20260913
CLEAN_ROOT=/root/autodl-tmp/FedIPR/data/cifar10
RECOVERED="$WORK_ROOT/recovered"
TRAIN_ROOT="$RECOVERED/data/codeword_k3_s314159_train_v2"
QUERY_ROOT="$RECOVERED/data/codeword_k3_s314159_query_v2"
DECOY_ROOT="$RECOVERED/data/codeword_k3_s314159_decoy_v2"
MANIFEST="$TRAIN_ROOT/codeword_manifest.json"
M0="$RECOVERED/checkpoint/model_nowm_smoke.t7"
RUN_NAME=codeword_k3_s314159_uniform_margin_stage1_e3_w05_m10_20260917_v1
RUN_DIR="$WORK_ROOT/runs/$RUN_NAME"

if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing existing run directory: $RUN_DIR" >&2
  exit 1
fi
case "${1:-preflight}" in
  preflight)
    "$RUN_PYTHON" -B preflight_uniform_margin.py \
      --work-root "$WORK_ROOT" --clean-root "$CLEAN_ROOT" --require-cuda
    exit 0
    ;;
  run) ;;
  *) echo "Usage: bash run_autodl_uniform_margin.sh [preflight|run]" >&2; exit 2 ;;
esac

mkdir -p -- "$WORK_ROOT/runs"
mkdir -- "$RUN_DIR"
"$RUN_PYTHON" -B preflight_uniform_margin.py \
  --work-root "$WORK_ROOT" --clean-root "$CLEAN_ROOT" --require-cuda \
  --out "$RUN_DIR/preflight.json" 2>&1 | tee "$RUN_DIR/preflight.console.log"
"$RUN_PYTHON" -B -m pip freeze > "$RUN_DIR/environment.txt"

"$RUN_PYTHON" -B train_codeword.py \
  --base-checkpoint "$M0" --manifest "$MANIFEST" \
  --train-root "$TRAIN_ROOT" --query-root "$QUERY_ROOT" --decoy-root "$DECOY_ROOT" \
  --dataset cifar10 --train-db-path "$CLEAN_ROOT" --test-db-path "$CLEAN_ROOT" \
  --stage 1 --identity id_0 --stage-epochs 3 --seed 314159 \
  --lr 0.0001 --batch-size 100 --wm-budget 1000 --samples-per-position 200 \
  --replay-mode uniform --margin-weight 0.5 --margin 1.0 --device cuda \
  --save-dir "$RUN_DIR/checkpoint" --log-dir "$RUN_DIR/log" \
  --results-dir "$RUN_DIR/ledger" --runname "$RUN_NAME" \
  --require-new-output-dirs 2>&1 | tee "$RUN_DIR/train.console.log"

"$RUN_PYTHON" -B eval_codeword.py \
  --m0-checkpoint "$M0" --checkpoint "$RUN_DIR/checkpoint/M_1_${RUN_NAME}.t7" \
  --manifest "$MANIFEST" --stage 1 --query-root "$QUERY_ROOT" --decoy-root "$DECOY_ROOT" \
  --train-db-path "$CLEAN_ROOT" --test-db-path "$CLEAN_ROOT" \
  --batch-size 100 --samples-per-position 200 --membership-fpr 0.05 \
  --epoch 3 --seed 314159 --runname "${RUN_NAME}_eval" \
  --out-dir "$RUN_DIR/evaluation" --require-new-output-dir \
  2>&1 | tee "$RUN_DIR/eval.console.log"

"$RUN_PYTHON" -B check_uniform_margin_run.py --run-dir "$RUN_DIR" --runname "$RUN_NAME"
