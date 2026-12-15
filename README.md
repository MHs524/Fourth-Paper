# How much ECG is enough?

A study of signal duration and lead count for automated 12-lead ECG diagnosis,
with a risk-controlled early-exit rule. Python (PyTorch) only, CPU only.

## Structure

```
code/       Python: data, model, training, evaluation, tables, figures
paper/      LaTeX manuscript (elsarticle)
data/       PTB-XL v1.0.3 (downloaded, not versioned)
results/    checkpoints, logs, JSON results, figures
PROTOCOL.md frozen study plan, written before the test fold was touched
```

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

## Paper

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
