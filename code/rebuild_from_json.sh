#!/usr/bin/env bash
# Rebuild numbers.tex, the tables and the figures from the evaluation JSON.
# Waits for the fixed-duration evaluation of seed 44, then rebuilds all three
# seeds together. Run from the project root:
#   bash code/rebuild_from_json.sh
set -u
cd "$(dirname "$0")/.."

while [ ! -f results/eval_fixed_s44.json ]; do
  sleep 20
done

py -3.9 code/make_numbers.py --tags ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 \
  --w16 width16_s42 width16_s43 width16_s44 \
  --w64 width64_s42 width64_s43 width64_s44 \
  --mean meanpool_s42 meanpool_s43 meanpool_s44 || exit 1
# Ablation rows for Table 6. Width and mean-pooling tags are wired in; a row
# appears only when all three seed eval files exist (see tab_ablation).
py -3.9 code/make_tables.py --full ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 \
  --w16 width16_s42 width16_s43 width16_s44 \
  --w64 width64_s42 width64_s43 width64_s44 \
  --mean meanpool_s42 meanpool_s43 meanpool_s44 || exit 1
py -3.9 code/make_figures.py --tags ltn_s42 ltn_s43 ltn_s44 || exit 1
echo REBUILD_DONE
