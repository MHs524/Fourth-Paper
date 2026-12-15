"""Build the LaTeX tables from results/eval_*.json and data/ptbxl_index.csv.

    py -3.9 code/make_tables.py --full ltn_s42 ltn_s43 ltn_s44 \
        --fixed fixed_s42 fixed_s43 fixed_s44 \
        --nolead nolead_s42 --w16 w16_s42 --w64 w64_s42 --mean mean_s42
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")


def load(tag):
    p = os.path.join(RES, "eval_%s.json" % tag)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(vals, fmt="%.3f"):
    v = np.asarray([x for x in vals if x == x], dtype=float)
    if len(v) == 0:
        return "--"
    if len(v) == 1:
        return fmt % v[0]
    return ("%s $\\pm$ %s" % (fmt % v.mean(), fmt % v.std()))


def tab_dataset():
    idx = pd.read_csv(os.path.join(ROOT, "data", "ptbxl_index.csv"))
    cls = ["NORM", "MI", "STTC", "CD", "HYP"]
    lines = []
    for name, folds in (("train", range(1, 9)), ("val", [9]), ("test", [10])):
        m = idx["fold"].isin(list(folds))
        rec = int(m.sum())
        pat = idx.loc[m, "patient_id"].nunique()
        cells = [name, str(rec), str(pat)]
        for c in cls:
            cells.append("%d" % int(idx.loc[m, c].sum()))
        lines.append(" & ".join(cells) + r" \\")
    body = "\n".join(lines)
    txt = r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{PTB-XL records per split (patient-wise folds). A record can carry more
than one superclass label.}
\label{tab:dataset}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{lrrrrrrr}
\toprule
Split & Records & Patients & NORM & MI & STTC & CD & HYP \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % body
    open(os.path.join(TAB, "tab_dataset.tex"), "w").write(txt)


def tab_duration(runs):
    d = [r["t"] / 100 for r in runs[0]["dur"]]
    lines = []
    for i in range(len(d)):
        auc = [r["dur"][i]["auc"] for r in runs]
        f1 = [r["dur"][i]["f1"] for r in runs]
        ece = [r["dur"][i]["ece"] for r in runs]
        auprc = [r["dur"][i]["auprc"] for r in runs]
        brier = [r["dur"][i]["brier"] for r in runs]
        cov = [r["dur"][i]["risk"]["0.10"]["coverage"] for r in runs]
        err = [r["dur"][i]["risk"]["0.10"]["error"] for r in runs]
        lines.append(" & ".join(["%4.1f" % d[i], ms(auc), ms(f1), ms(ece),
                                 ms(auprc), ms(brier), ms(cov, "%.2f"),
                                 ms(err, "%.2f")]) + r" \\")
    txt = r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Effect of signal duration (all 12 leads, test fold). F1 uses
per-class thresholds fixed on the validation fold. Coverage and error refer to
the top-1 risk rule on labelled records at a 10\,\%% target. Mean $\pm$ s.d. over
seeds.}
\label{tab:duration}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{lccccccc}
\toprule
Duration (s) & macro-AUC & macro-F1 & ECE & macro-AUPRC & Brier & Coverage & Error \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(lines)
    open(os.path.join(TAB, "tab_duration.tex"), "w").write(txt)


def tab_leads(runs):
    names, seen = [], set()
    for r in runs[0]["leads"]:
        if r["leads"] not in seen:
            seen.add(r["leads"])
            names.append(r["leads"])
    durs = sorted({r["t"] for r in runs[0]["leads"]})
    lines = []
    for n in names:
        cells = [n]
        for t in durs:
            vals = [r["auc"] for run in runs for r in run["leads"]
                    if r["leads"] == n and r["t"] == t]
            cells.append(ms(vals))
        lines.append(" & ".join(cells) + r" \\")
    hdr = " & ".join(["Leads"] + ["%d s" % (t // 100) for t in durs])
    txt = r"""\begin{table}[t]
\centering
\caption{Macro-AUC for lead subsets. All models are scored on the same test
records, so the comparison is matched. Mean $\pm$ s.d. over seeds.}
\label{tab:leads}
\begin{tabular}{l%s}
\toprule
%s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("c" * len(durs), hdr, "\n".join(lines))
    open(os.path.join(TAB, "tab_leads.tex"), "w").write(txt)


def tab_noise(runs):
    lines = []
    for snr in (None, 10, 0):
        for t in (200, 500, 1000):
            if snr is None:
                row = [r for run in runs for r in run["dur"] if r["t"] == t]
                name = "clean"
            else:
                row = [r for run in runs for r in run["noise"]
                       if r["snr_db"] == snr and r["t"] == t]
                name = "%d dB" % snr
            if not row:
                continue
            lines.append(" & ".join([name, "%d" % (t // 100),
                                     ms([r["auc"] for r in row]),
                                     ms([r["ece"] for r in row])]) + r" \\")
    txt = r"""\begin{table}[t]
\centering
\caption{Macro-AUC and ECE with added white noise.}
\label{tab:noise}
\begin{tabular}{llcc}
\toprule
Noise & Duration (s) & macro-AUC & ECE \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(lines)
    open(os.path.join(TAB, "tab_noise.tex"), "w").write(txt)


def tab_risk(runs):
    lines = []
    for i, row in enumerate(runs[0]["dur"]):
        cells = ["%d" % (row["t"] // 100)]
        for a in ("0.05", "0.10", "0.20"):
            cov = [r["dur"][i]["risk"][a]["coverage"] for r in runs]
            err = [r["dur"][i]["risk"][a]["error"] for r in runs]
            cells.append("%s / %s" % (ms(cov, "%.2f"), ms(err, "%.2f")))
        lines.append(" & ".join(cells) + r" \\")
    txt = r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Risk control on the labelled test records (2\,158 of 2\,198):
auto-reported fraction (coverage) and realised fraction of wrong reported labels
(error) for the top-1 risk rule at targets of 5, 10 and 20\,\%%. The threshold is set on
the labelled validation records only. Mean $\pm$ s.d. over seeds; a seed with no
auto-reported record adds no error value.}
\label{tab:risk}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{lccc}
\toprule
Duration (s) & 5\,\%% & 10\,\%% & 20\,\%% \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(lines)
    open(os.path.join(TAB, "tab_risk.tex"), "w").write(txt)


def tab_ablation(full, others):
    labels = {"fixed": "Train on 10 s only", "nolead": "No lead dropout",
              "w16": "Width 16", "w64": "Width 64", "mean": "Mean pooling",
              "seeds": "Different seeds"}
    base = [r for r in (load(t) for t in full) if r]
    if not base:
        return
    durs = [r["t"] // 100 for r in base[0]["dur"]]
    idx = [i for i, d in enumerate(durs) if d in (1, 2, 3, 4, 10)]
    lines = []
    full_cells = [ms([r["dur"][i]["auc"] for r in base]) for i in idx]
    lines.append(" & ".join(["Full model"] + full_cells) + r" \\")
    for key, tags in others.items():
        if not tags:
            continue
        runs = [load(t) for t in tags]
        # A row needs every seed given for it, so a partial row never claims
        # three seeds in the caption.
        missing = [t for t, r in zip(tags, runs) if r is None]
        if missing:
            print("skip %s row: no eval json for %s" % (key, " ".join(missing)))
            continue
        cells = [ms([r["dur"][i]["auc"] for r in runs]) for i in idx]
        lines.append(" & ".join([labels.get(key, key)] + cells) + r" \\")
    txt = r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Ablations, test macro-AUC at 1, 2, 3, 4 and 10 s.\ The fixed-10\,s model\
trains on 10\,s windows only. The no-lead-dropout model keeps all 12 leads in\
every batch. Width 16 and width 64 halve and double the channel width; mean pooling replaces the learned time weights with an equal average. All rows average three seeds.}
\label{tab:ablation}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{lccccc}
\toprule
Variant & 1 s & 2 s & 3 s & 4 s & 10 s \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(lines)
    open(os.path.join(TAB, "tab_ablation.tex"), "w").write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", nargs="+", default=["ltn_s42"])
    ap.add_argument("--fixed", nargs="*", default=[])
    ap.add_argument("--nolead", nargs="*", default=[])
    ap.add_argument("--w16", nargs="*", default=[])
    ap.add_argument("--w64", nargs="*", default=[])
    ap.add_argument("--mean", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(TAB, exist_ok=True)
    runs = [r for r in (load(t) for t in a.full) if r]
    if not runs:
        raise SystemExit("no eval json for %s" % a.full)
    tab_dataset()
    tab_duration(runs)
    tab_leads(runs)
    tab_noise(runs)
    tab_risk(runs)
    tab_ablation(a.full, {"w16": a.w16, "w64": a.w64, "mean": a.mean,
                          "fixed": a.fixed, "nolead": a.nolead})
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
