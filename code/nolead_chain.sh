#!/usr/bin/env bash
# Train the no-lead-dropout ablation (seed 42), evaluate it, then rebuild the
# numbers and the tables so the row joins Table 6. Run from the project root:
#   bash code/nolead_chain.sh
set -u
cd "$(dirname "$0")/.."

if [ ! -f results/checkpoints/nolead_s42.pt ]; then
  py -3.9 code/train.py --tag nolead_s42 --seed 42 --no_lead_dropout \
    > results/logs/nolead_s42_train.log 2>&1 || { echo TRAIN_FAILED; exit 1; }
fi
echo TRAIN_DONE

if [ ! -f results/eval_nolead_s42.json ]; then
  py -3.9 code/evaluate.py --tag nolead_s42 \
    > results/logs/nolead_s42_eval.log 2>&1 || { echo EVAL_FAILED; exit 1; }
fi
echo EVAL_DONE

py -3.9 code/make_numbers.py --tags ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 || exit 1
py -3.9 code/make_tables.py --full ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 || exit 1
echo TABLES_DONE

cd paper
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1
echo "pdf_errors=$(grep -c '^!' main.log)"
echo "pdf_undef=$(grep -ic undefined main.log)"
echo "pdf_overfull=$(grep -c -F 'Overfull \hbox' main.log)"
echo CHAIN_DONE
