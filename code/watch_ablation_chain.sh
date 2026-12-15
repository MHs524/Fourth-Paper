#!/usr/bin/env bash
# Wait for code/ablation_chain.sh to finish, then build the summary table.
# It polls results/logs/ablation_chain.log, so it does not touch training and
# never starts a run. Paper files are not touched; the only outputs are
# results/ablation_summary.md (from summarise_ablations.py) and its log.
# Run from the project root, in the background:
#   nohup bash code/watch_ablation_chain.sh > results/logs/ablation_watch.log 2>&1 &
set -u
cd "$(dirname "$0")/.."

CHAIN_LOG="${CHAIN_LOG:-results/logs/ablation_chain.log}"
SUMMARY_LOG="${SUMMARY_LOG:-results/logs/ablation_summary.log}"
MAX_TRIES="${MAX_TRIES:-1440}"   # 1440 x 60 s = 24 h
SLEEP_S="${SLEEP_S:-60}"

if [ ! -f "$CHAIN_LOG" ]; then
  echo "watch: no chain log at $CHAIN_LOG"
  exit 1
fi

echo "watch: started $(date '+%Y-%m-%d %H:%M') on $CHAIN_LOG"
TRIES=0
while [ "$TRIES" -lt "$MAX_TRIES" ]; do
  if grep -q '^CHAIN_DONE' "$CHAIN_LOG"; then
    echo "watch: CHAIN_DONE found $(date '+%Y-%m-%d %H:%M')"
    py -3.9 code/summarise_ablations.py > "$SUMMARY_LOG" 2>&1
    RC=$?
    echo "watch: summary exit $RC, log $SUMMARY_LOG"
    exit "$RC"
  fi
  if grep -qE 'TRAIN_FAILED|EVAL_FAILED|TRAIN_INCOMPLETE' "$CHAIN_LOG"; then
    echo "watch: chain stopped with an error, no summary built"
    grep -E 'TRAIN_FAILED|EVAL_FAILED|TRAIN_INCOMPLETE' "$CHAIN_LOG" | tail -n 1
    exit 1
  fi
  sleep "$SLEEP_S"
  TRIES=$((TRIES + 1))
done

echo "watch: gave up after $MAX_TRIES checks, no CHAIN_DONE found"
exit 1
