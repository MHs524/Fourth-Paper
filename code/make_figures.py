"""Build the paper figures from results/eval_*.json.

Every figure reads numbers from the evaluation JSON files and nothing else.
Output: paper/figures/*.pdf

    py -3.9 code/make_figures.py --tags ltn_s42 ltn_s43 ltn_s44
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 120, "savefig.bbox": "tight"})


def load(tags):
    out = []
    for t in tags:
        p = os.path.join(RES, "eval_%s.json" % t)
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def agg(runs, key, field):
    vals = np.array([[r[key][i][field] for i in range(len(r[key]))]
                     for r in runs], dtype=float)
    return np.nanmean(vals, 0), np.nanstd(vals, 0)


def fig_duration(runs):
    d = np.array([x["t"] for x in runs[0]["dur"]], dtype=float) / 100.0
    auc, auc_sd = agg(runs, "dur", "auc")
    ece, _ = agg(runs, "dur", "ece")
    cov = np.array([[r["dur"][i]["risk"]["0.10"]["coverage"]
                     for i in range(len(d))] for r in runs])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].errorbar(d, auc, yerr=auc_sd, marker="o", capsize=2, lw=1.2)
    ax[0].set_xlabel("signal duration (s)")
    ax[0].set_ylabel("macro-AUC")
    ax[0].set_title("(a) discrimination vs duration")
    ax[1].plot(d, ece, marker="s", lw=1.2, label="ECE")
    ax2 = ax[1].twinx()
    ax2.plot(d, cov.mean(0), marker="^", lw=1.2, color="tab:red",
             label="coverage at 10 % risk")
    ax2.set_ylabel("coverage", color="tab:red")
    ax2.grid(False)
    ax[1].set_xlabel("signal duration (s)")
    ax[1].set_ylabel("ECE")
    ax[1].set_title("(b) calibration and auto-report rate")
    for a in ax:
        a.set_xticks(d)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_duration.pdf"))
    plt.close(fig)


def fig_grid(runs):
    rows = runs[0]["grid"]
    ns = sorted({r["n_leads"] for r in rows})
    ds = sorted({r["t"] for r in rows})
    m = np.zeros((len(ns), len(ds)))
    for i, n in enumerate(ns):
        for j, t in enumerate(ds):
            v = [r["auc"] for r in rows if r["n_leads"] == n and r["t"] == t]
            m[i, j] = np.mean(v) if v else np.nan
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    im = ax.imshow(m, origin="lower", aspect="auto", cmap="viridis",
                   extent=[-0.2, len(ds) - 0.8, -0.2, len(ns) - 0.8])
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([str(int(d)) for d in ds])
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([str(n) for n in ns])
    ax.set_xlabel("duration (s)")
    ax.set_ylabel("number of leads")
    ax.grid(False)
    cs = ax.contour(np.arange(len(ds)), np.arange(len(ns)), m, levels=6,
                    colors="white", linewidths=0.6)
    ax.clabel(cs, fmt="%.3f", fontsize=6)
    fig.colorbar(im, ax=ax, label="macro-AUC")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_grid.pdf"))
    plt.close(fig)


def fig_risk(runs):
    d = np.array([x["t"] for x in runs[0]["dur"]], dtype=float) / 100.0
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for a, c in (("0.05", "tab:blue"), ("0.10", "tab:orange"),
                 ("0.20", "tab:green")):
        cov = np.array([[r["dur"][i]["risk"][a]["coverage"]
                         for i in range(len(d))] for r in runs])
        err = np.array([[r["dur"][i]["risk"][a]["error"]
                         for i in range(len(d))] for r in runs])
        ax[0].plot(d, cov.mean(0), marker="o", lw=1.2, color=c,
                   label="target %s %%" % (float(a) * 100))
        ax[1].plot(d, err.mean(0), marker="o", lw=1.2, color=c,
                   label="target %s %%" % (float(a) * 100))
        ax[1].axhline(float(a), ls=":", color=c, lw=0.8)
    ax[0].set_xlabel("signal duration (s)")
    ax[0].set_ylabel("fraction of labelled records auto-reported")
    ax[0].set_title("(a) coverage")
    ax[1].set_xlabel("signal duration (s)")
    ax[1].set_ylabel("fraction of wrong reported labels")
    ax[1].set_title("(b) realised error vs target (dotted)")
    for a in ax:
        a.set_xticks(d)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_risk.pdf"))
    plt.close(fig)


def fig_leads(runs):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    names = [r["leads"] for r in runs[0]["leads"]]
    durs = sorted({r["t"] for r in runs[0]["leads"]})
    uniq = []
    for n in names:
        if n not in uniq:
            uniq.append(n)
    x = np.arange(len(uniq))
    w = 0.8 / len(durs)
    for j, t in enumerate(durs):
        means, sds = [], []
        for n in uniq:
            vals = [r["auc"] for run in runs for r in run["leads"]
                    if r["leads"] == n and r["t"] == t]
            means.append(np.nanmean(vals) if vals else np.nan)
            sds.append(np.nanstd(vals) if vals else np.nan)
        ax.bar(x + (j - (len(durs) - 1) / 2) * w, means, width=w,
               yerr=sds, capsize=2, error_kw=dict(lw=0.7),
               label="%d s" % (t // 100))
    ax.set_xticks(x)
    # Spell out single-lead names: a bare "I" reads as the digit 1.
    display = {'12': '12 leads', 'I+II+V1+V5': 'I, II, V1, V5',
               'I+II': 'I, II', 'I': 'Lead I', 'II': 'Lead II',
               'V1': 'Lead V1'}
    ax.set_xticklabels([display.get(n, n) for n in uniq], rotation=30,
                       ha="right", fontsize=8)
    ax.set_ylabel("macro-AUC")
    ax.set_ylim(0.5, max(0.95, np.nanmax(means) + np.nanmax(sds) + 0.05))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_leads.pdf"))
    plt.close(fig)


def fig_noise(runs):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for snr, ls in ((None, "-"), (10, "--"), (0, ":")):
        if snr is None:
            keys_t = sorted({r["t"] for run in runs for r in run["dur"]})
            means, sds = [], []
            for t in keys_t:
                vals = [r["auc"] for run in runs for r in run["dur"]
                        if r["t"] == t]
                means.append(np.nanmean(vals))
                sds.append(np.nanstd(vals))
            d = [t / 100 for t in keys_t]
            ax.errorbar(d, means, yerr=sds, marker="o", ls=ls, lw=1.2,
                        capsize=2, label="clean")
        else:
            keys_t = sorted({r["t"] for run in runs for r in run["noise"]
                             if r["snr_db"] == snr})
            means, sds = [], []
            for t in keys_t:
                vals = [r["auc"] for run in runs for r in run["noise"]
                        if r["snr_db"] == snr and r["t"] == t]
                means.append(np.nanmean(vals) if vals else np.nan)
                sds.append(np.nanstd(vals) if vals else np.nan)
            d = [t / 100 for t in keys_t]
            ax.errorbar(d, means, yerr=sds, marker="o", ls=ls, lw=1.2,
                        capsize=2, label="%d dB SNR" % snr)
    ax.set_xlabel("signal duration (s)")
    ax.set_ylabel("macro-AUC")
    ax.set_xticks([2, 5, 10])
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_noise.pdf"))
    plt.close(fig)


def table_duration(runs, path):
    d = np.array([x["t"] for x in runs[0]["dur"]], dtype=float) / 100.0
    rows = []
    for key, fmt in (("auc", "%.3f"), ("f1", "%.3f"), ("ece", "%.3f")):
        m, s = agg(runs, "dur", key)
        rows.append((key, m, s))
    cov = np.array([[r["dur"][i]["risk"]["0.10"]["coverage"]
                     for i in range(len(d))] for r in runs])
    lines = []
    for i in range(len(d)):
        cells = ["%4.1f" % d[i]]
        for _, m, s in rows:
            cells.append(("%s $\\pm$ %s" % (fmt % m[i], fmt % s[i]))
                         .replace("$\\pm$ 0.", "$\\pm$ 0."))
        cells.append("%.2f" % cov[:, i].mean())
        lines.append(" & ".join(cells) + r" \\")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["ltn_s42"])
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    runs = load(a.tags)
    if not runs:
        raise SystemExit("no eval json for %s" % a.tags)
    print("runs:", [r["tag"] for r in runs])
    fig_duration(runs)
    fig_grid(runs)
    fig_risk(runs)
    fig_leads(runs)
    fig_noise(runs)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
