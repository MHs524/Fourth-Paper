# Deviations from PROTOCOL.md

PROTOCOL.md was frozen on 2026-12-12. This file records every change made
after that date, with the reason.

## 1. Risk rule: set-level to top-1 on labelled records (2026-12-15)

**What the protocol says.** The risk rule reports the set of labels with
probability at or above a threshold $t$. An error means the reported set
differs from the truth. The rule reports the realised error and coverage at
targets of 5, 10 and 20%. The 16:40 note of the freeze adds that the rule is
applied only to records that carry at least one diagnostic superclass.

**What the release actually computes.** `code/evaluate.py` (saved 2026-12-12
16:47, before the test evaluation JSON files were written at 16:56) computes
two variants:

- `risk["0.05"]`, `risk["0.10"]`, `risk["0.20"]`: `top1_threshold` and
  `top1_report` from `code/metrics.py`. The model reports only the most likely
  superclass when its probability is at least $t$, and abstains otherwise. An
  error means that label is not in the true label set. Each entry has
  `set_size: 1.0`.
- `risk["set0.30"]`: `risk_threshold` and `risk_report`, the set-level rule at
  a 30% target. Comment in the code: "control of the whole label set is
  reported at the level it can reach".

Both variants use only records with at least one diagnostic superclass
(`n_labelled = 2158` of 2198 test records).

**Reason.** The release computes the set-level rule only at a 30% target
(the code comment says "at the level it can reach"). It has no set-level
result at 5, 10 or 20%. At 10 s and a 30% target the three seeds give coverage
0.52, 0.47 and 0.52, and error 0.28, 0.27 and 0.28, near the 30% target. A
rule at this error level cannot meet the frozen 10% target. The top-1 rule
does reach the frozen 5, 10 and 20% targets in the JSON, so the paper reports
it. The text says the protocol fixed four hypotheses and reports the result
with the data as released.

**Update 2026-12-15 (set-level rule computed at the frozen targets).**
`code/set_risk.py` re-scores the val and test folds with the saved `ltn`
checkpoints (no retraining) and writes `results/set_risk.json`. Check:
the recomputed 30 % set-level values and the 10 % top-1 values reproduce
the released JSON exactly (max. abs. difference 0). At 5, 10 and 20 % no
threshold on the 0.01 grid meets the bound with at least 20 reported val
records, at any duration or seed: the smallest val upper bound is
0.202-0.270 at 2 s and longer and 0.319-0.321 at 1 s, so coverage is 0 and
the error is undefined. At 30 %, mean test coverage is 0.50 at 10 s (error
0.28, mean set size 1.00) and 0 at 1 s. The paper now reports this in the
Discussion and Limitations. The top-1 rule remains the rule with results
at the frozen targets, because it alone can meet them.

**Effect on the hypotheses.** H3 was tested on the top-1 numbers from the
JSON: realised error stays near the target (0.09 at 10 s and a 10% target),
but coverage at 10 s is 0.47, under one half. H3 stays "partly supported and
partly failed".

**Text changes in `paper/main.tex` (numbers unchanged).**
- Abstract, Introduction, Related work, Method (Risk control), Results
  (Risk control), Results (Hypotheses: no change), Discussion (risk
  paragraph), Limitations and Conclusion now say: the rule reports the single
  most likely label, an error means that label is not in the true label set,
  and only labelled test records (2 158 of 2 198) are used.
- Table 3 caption and Figure 3 axis labels now name the top-1 rule on
  labelled test records. The caption and axis text were changed in
  `code/make_tables.py` and `code/make_figures.py`, and the table and
  `paper/figures/fig_risk.pdf` were rebuilt from the JSON.
- The sentence that said coverage is low because of the label-set structure
  was removed. Only the measured facts remain.

## 2. Number of records without a diagnostic superclass: 19% to 1.9% (2026-12-15)

PROTOCOL.md said that records without a diagnostic superclass "cap the
attainable error at about 19%". `data/ptbxl_index.csv` holds 411 such records
out of 21 799 (1.89%). PROTOCOL.md, `code/evaluate.py` (comment only, no logic
change) and the Discussion now say about 1.9%.

## 3. Wording of the frozen question (2026-12-15)

**What the protocol says.** The title is "How much ECG is enough?". The
Question asks: "For automated 12-lead ECG diagnosis, what buys more accuracy:
more signal duration or more leads? And can a model stop early, with a
controlled risk of reporting a wrong label set, when the signal is short?"
`README.md` also calls the rule a "risk-controlled early-exit rule".

**What the paper says.** The title is "Duration and Lead-Count Trade-Offs for
ECG Classification with Risk-Controlled Reporting". The paper asks how
duration and lead count trade off for any lead subset, and whether a risk rule
can bound the error of a reported label. The phrase "early exit" appears
nowhere in the paper.

**Reason.** The runs measure accuracy, calibration and risk-rule coverage at
fixed durations (1-10 s) and fixed lead sets. They train and test no stopping
policy, and the rule does not choose a stopping time. The paper therefore
makes no claim about stopping early. The hypotheses H1-H4 in PROTOCOL.md are
unchanged.

## 4. H3 wording: "test records" to "labelled test records" (2026-12-15)

**What the protocol says.** H3 reads: the risk rule "auto-reports at least
half of the test records at 10 % risk".

**What the paper says.** H3 in Section 5.1, the abstract, Section 6.2, the
Discussion and the Limitations say "labelled test records".

**Reason.** The 16:40 note of the freeze (item 1) limits the rule to records
with at least one diagnostic superclass, 2 158 of the 2 198 test records. The
other 40 records never enter the rule, so "test records" would count records
that the rule cannot report. The bar itself (one half) is unchanged.

## 5. Protocol items that the paper does not report (2026-12-15)

These items are in PROTOCOL.md but have no result in `results/*.json`, and
the paper does not claim them. (Updated 2026-12-15: the set-level rule at
5, 10 and 20 % is now computed in `results/set_risk.json` by
`code/set_risk.py` without retraining, with the result above; the
following gaps remain.)

- **Baselines.** The protocol lists a confidence threshold on the maximum
  class probability and an entropy threshold as comparison rules. The release
  computes neither; only the fixed-10 s model and the published benchmark
  (as context) are reported.
- **Inference time.** The protocol says wall-clock time for training and
  inference is reported. The paper reports training time (about 2.5 min per
  epoch on 8 CPU threads) and does not report inference time.
- **Mean set size.** The protocol asks for the mean set size. The top-1 rule
  always reports one label (`set_size: 1.0`), so the paper states this in words
  ("one label at a time") and Table 3 gives coverage and error.
- **Earliest duration with coverage >= 50 % at 10 % risk.** Coverage at the
  10 % target reaches at most 0.47 at 10 s, so no duration meets the 50 % bar.
  The paper reports this as the H3 failure.
- **AUPRC and Brier score.** The protocol lists both in the duration sweep.
  Both are in the JSON files. (Updated 2026-12-15: both are now reported in
  Table 1 and in the Duration results text; the paper still reports
  macro-AUC, macro-F1 and ECE as its main measures.)
- **Bootstrap ranges and Holm correction.** The protocol asks for a paired
  patient-level bootstrap (2 000 resamples, patients as units) for the
  difference between the full model and each ablation, with alpha = 0.05
  and Holm correction across the ablation family. The release computes
  neither; it has no bootstrap code. The paper reports mean and standard
  deviation over the three seeds and makes no significance claim.
- **Temperature selection.** The protocol lists temperature among the
  quantities the validation fold selects. The release computes no
  temperature and the paper reports no temperature scaling; calibration is
  reported as measured (ECE by duration).
- **Zero-padding baseline.** The protocol lists a fixed 10 s model with zero
  padding at shorter durations as a comparison baseline. The release does
  not compute it. The reported fixed-10 s ablation trains on 10 s windows
  only and is tested on centred short windows with no padding (the model
  accepts any window length).
