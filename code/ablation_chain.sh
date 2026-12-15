#!/usr/bin/env bash
# Train and evaluate the remaining protocol ablations: width 16, width 64 and
# mean pooling, each for seeds 42, 43 and 44. Results only: this script does
# not touch paper/*.tex or the PDF. Run from the project root:
#   bash code/ablation_chain.sh
#
# A run counts as done only when train.py has written its train JSON with all
# 20 epochs (results/logs/<tag>_train.json). A checkpoint file alone does not
# count, because an interrupted run leaves a partial checkpoint behind.
set -u
cd "$(dirname "$0")/.."

train_done() {
  TAG="$1"
  py -3.9 -c "
import json, sys
try:
    d = json.load(open('results/logs/${TAG}_train.json'))
except Exception:
    sys.exit(1)
sys.exit(0 if len(d.get('epochs', [])) == 20 else 1)
" >/dev/null 2>&1
}

run_one() {
  TAG="$1"; shift
  if ! train_done "$TAG"; then
    if [ -f "results/checkpoints/${TAG}.pt" ]; then
      echo "INCOMPLETE ${TAG}: checkpoint without a finished train JSON, retraining"
      rm -f "results/checkpoints/${TAG}.pt" "results/checkpoints/${TAG}_last.pt" \
          "results/eval_${TAG}.json"
    fi
    py -3.9 code/train.py --tag "$TAG" "$@" \
      > "results/logs/${TAG}_train.log" 2>&1 || { echo "TRAIN_FAILED ${TAG}"; exit 1; }
    if ! train_done "$TAG"; then
      echo "TRAIN_INCOMPLETE ${TAG}"; exit 1
    fi
  fi
  echo "TRAIN_DONE ${TAG}"
  if [ ! -f "results/eval_${TAG}.json" ]; then
    py -3.9 code/evaluate.py --tag "$TAG" \
      > "results/logs/${TAG}_eval.log" 2>&1 || { echo "EVAL_FAILED ${TAG}"; exit 1; }
  fi
  echo "EVAL_DONE ${TAG}"
}

for SEED in 42 43 44; do
  run_one "width16_s${SEED}" --seed "$SEED" --width 16
done
for SEED in 42 43 44; do
  run_one "width64_s${SEED}" --seed "$SEED" --width 64
done
for SEED in 42 43 44; do
  run_one "meanpool_s${SEED}" --seed "$SEED" --mean_pool
done

echo CHAIN_DONE
