# Protocol v1.0 — "How much ECG is enough?"

Frozen on 2026-12-12, before any model result on the test fold was seen.
Any change after this date is written in `DEVIATIONS.md` with the reason.

## Question

For automated 12-lead ECG diagnosis, what buys more accuracy: more signal
duration or more leads? And can a model stop early, with a controlled risk of
reporting a wrong label set, when the signal is short?

## Data

PTB-XL v1.0.3, `records100` (100 Hz, 10 s, 12 leads, 21 799 records).

Split (patient-wise, from the PTB-XL authors):
train folds 1-8 (17 418 records, 15 023 patients), val fold 9
(2 183 records), test fold 10 (2 198 records). Counts were checked against
data/ptbxl_index.csv after the cache was built; the counts written on the day
of the freeze came from the dataset paper and included records whose superclass
labels are empty..
Labels: five diagnostic superclasses NORM, MI, STTC, CD, HYP.
Records with no diagnostic superclass carry an all-zero label vector and are
kept; they lower every metric for every model in the same way.

The validation fold selects: epoch, per-class F1 thresholds, temperature, and
the conformal threshold. The test fold is used once, for the reported numbers.

## Model

`LeadTemporalNet`, 37 847 parameters:
per-lead stem (3 strided conv blocks) -> masked cross-lead attention ->
3 dilated residual blocks -> masked attention pooling over time -> 5 logits.

Training sees random windows of 0.8-10 s and random lead subsets (all 12 leads
with p = 0.5, otherwise 1-12 leads, with lead I kept in half of the partial
cases). No padding is used. Augmentation: random sign and gain, light noise.

## Measurements

1. **Duration sweep** 1, 2, 3, 4, 6, 8, 10 s, all 12 leads: macro-AUC,
   macro-F1 (thresholds from val), AUPRC, ECE, Brier, and the risk-controlled
   coverage at 5 %, 10 %, 20 % target error.
2. **Lead sweep** 12, I+II+V1+V5, I+II, I, II, V1 at 2 s and 10 s.
3. **Trade-off grid** lead counts 1, 2, 3, 4, 6, 12 against durations
   2, 4, 6, 10 s: macro-AUC. The fitted slope gives the exchange rate between
   one more lead and one more second.
4. **Noise** 10 dB and 0 dB added Gaussian noise at 2, 5, 10 s.
5. **Risk control** (added 16:40 on the day of the freeze, before the
test fold was evaluated: the rule is applied to records that carry at least
one diagnostic superclass, because a record without a label can never have a
correct reported set, which caps the attainable error at about 1.9\%).
   A threshold on the probabilities, fixed on the validation
   fold, such that a Clopper-Pearson upper bound at delta = 0.1 on the error
   rate of the reported sets stays below alpha. The guarantee is on the chance
   that a reported label set contains at least one wrong label.
   Reported: empirical error, coverage, mean set size, and the earliest
   duration with coverage >= 50 % at 10 % risk.

## Ablations

* trained on 10 s windows only (fixed-input baseline), tested on all durations
* trained without lead dropout (12 leads only)
* width 16 and 64 instead of 32
* mean pooling instead of attention pooling over time

## Baselines for comparison

* fixed 10 s model with zero padding at shorter durations
* confidence threshold on the maximum class probability (no conformal step)
* entropy threshold
* the 5-class macro-AUC of the published PTB-XL benchmark (Strodthoff et al.
  2021, 0.93 at 500 Hz, 10 s). We compare as context, not as a matched
  experiment, because the backbone and the sampling rate differ.

## Statistics

Three seeds per configuration. Report mean and standard deviation over seeds.
Paired patient-level bootstrap (2 000 resamples, patients as units) for the
difference between the full model and each ablation. Alpha = 0.05, Holm
correction across the ablation family.

## What counts as support

* H1: macro-AUC rises with duration up to at least 6 s, with a positive
  slope of at least 0.005 AUC per second over the 1-6 s range.
* H2: one extra second is worth less than one extra lead-set upgrade at short
  durations (exchange rate < 1 lead per second).
* H3: the risk-controlled policy keeps the test error under the target and
  auto-reports at least half of the test records at 10 % risk.
* H4: duration-agnostic training beats fixed 10 s training at every duration
  below 6 s by at least 0.01 macro-AUC, mean over seeds.

A claim that the data does not support is reported as unsupported. The paper
says so in the abstract.

## Compute

CPU only (8 threads). Wall-clock time for training and inference is reported,
because deployment cost is part of the argument.
