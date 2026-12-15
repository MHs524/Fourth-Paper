#!/usr/bin/env bash
# Train and evaluate the no-lead-dropout ablation for seeds 43 and 44, then
# rebuild the numbers, the tables and the PDF so the row in Table 6 shows a
# mean and s.d. over three seeds. Run from the project root:
#   bash code/nolead_chain2.sh
set -u
cd "$(dirname "$0")/.."

NL="nolead_s42 nolead_s43 nolead_s44"

for SEED in 43 44; do
  TAG="nolead_s${SEED}"
  if [ ! -f "results/checkpoints/${TAG}.pt" ]; then
    py -3.9 code/train.py --tag "$TAG" --seed "$SEED" --no_lead_dropout \
      > "results/logs/${TAG}_train.log" 2>&1 || { echo "TRAIN_FAILED ${TAG}"; exit 1; }
  fi
  echo "TRAIN_DONE ${TAG}"
  if [ ! -f "results/eval_${TAG}.json" ]; then
    py -3.9 code/evaluate.py --tag "$TAG" \
      > "results/logs/${TAG}_eval.log" 2>&1 || { echo "EVAL_FAILED ${TAG}"; exit 1; }
  fi
  echo "EVAL_DONE ${TAG}"
done

py -3.9 code/make_numbers.py --tags ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead $NL || exit 1
py -3.9 code/make_tables.py --full ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead $NL || exit 1
echo TABLES_DONE

cd paper
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1
echo "pdf_errors=$(grep -c '^!' main.log)"
echo "pdf_undef=$(grep -ic undefined main.log)"
echo "pdf_overfull=$(grep -c -F 'Overfull \hbox' main.log)"
echo CHAIN_DONE
