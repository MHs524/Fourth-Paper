# How much ECG is enough?

A study of signal duration and lead count for automated 12-lead ECG diagnosis,
with a risk rule that bounds the error of a reported label. Python (PyTorch)
only, CPU only. The frozen study plan is `PROTOCOL.md`; every change from it
is recorded in `DEVIATIONS.md`.

## Structure

```
code/       Python: data, model, training, evaluation, tables, figures
data/ptbxl_index.csv  record index (fold, patient, five superclass labels),
                      needed by make_tables.py; the signals are not released
results/    evaluation JSON files and results/set_risk.json
PROTOCOL.md frozen study plan, written before the test fold was touched
DEVIATIONS.md changes from the plan, with reasons
```

The LaTeX manuscript is not part of this release. Checkpoints and logs are
not released either.

## Rebuild the tables and figures from the JSON

No training and no download are needed. Run from the project root:

```bash
mkdir -p paper/tables paper/figures
py -3.9 code/make_numbers.py --tags ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 \
  --w16 width16_s42 width16_s43 width16_s44 \
  --w64 width64_s42 width64_s43 width64_s44 \
  --mean meanpool_s42 meanpool_s43 meanpool_s44
py -3.9 code/make_tables.py --full ltn_s42 ltn_s43 ltn_s44 \
  --fixed fixed_s42 fixed_s43 fixed_s44 --nolead nolead_s42 nolead_s43 nolead_s44 \
  --w16 width16_s42 width16_s43 width16_s44 \
  --w64 width64_s42 width64_s43 width64_s44 \
  --mean meanpool_s42 meanpool_s43 meanpool_s44
py -3.9 code/make_figures.py --tags ltn_s42 ltn_s43 ltn_s44
```

This writes `paper/numbers.tex`, the six files in `paper/tables/` and the
five figures in `paper/figures/`.

## Data

PTB-XL v1.0.3 from PhysioNet. `records100` only: 21 799 records, 12 leads,
100 Hz, 10 s.

```bash
py -3.9 code/download_data.py            # parallel download, ~1.8 GB
cd data && unzip -q ptbxl.zip && mv ptb-xl-a-large-publicly-available-* ptbxl
py -3.9 code/ptbxl.py                    # build cache (~1 GB, a few minutes)
```

## Train

```bash
py -3.9 code/train.py --tag ltn_s42 --seed 42 --epochs 20
```

The model sees random windows of 0.8-10 s and random lead subsets, so one set
of weights covers every duration and every lead set. A full run takes about
an hour on 8 CPU threads.

## Evaluate

```bash
py -3.9 code/evaluate.py --tag ltn_s42
```

Writes `results/eval_ltn_s42.json`: duration sweep, lead sweep, the
lead-count/duration grid, noise runs, and the risk-controlled coverage.

`code/set_risk.py` computes the set-level risk rule at 5, 10, 20 and 30 %
from the saved checkpoints and writes `results/set_risk.json`.
