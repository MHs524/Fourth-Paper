"""Set-level risk rule at 5, 10, 20 % from the saved checkpoints (no training).

The protocol rule reports the set of labels with probability at or above a
threshold t; an error means the reported set differs from the truth. The
release JSON holds this rule only at 30 % (risk["set0.30"]). This script
re-scores the val and test folds with each saved ltn checkpoint, fixes the
threshold on the labelled val records with metrics.risk_threshold (same
Clopper-Pearson bound, delta = 0.1, at least 20 reported), and reports
coverage, error and mean set size on the labelled test records, for every
duration in the sweep. Alphas 0.05, 0.10, 0.20 are the frozen targets;
0.30 is included only as a check against the released JSON values.

    py -3.9 code/set_risk.py --tags ltn_s42 ltn_s43 ltn_s44

Writes results/set_risk.json. A threshold of 1.01 means that no threshold
on the 0.01 grid met the target with at least 20 reported val records, so
the rule reports nothing on test (coverage 0, error null in the JSON).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import evaluate as E
import metrics as M
import ptbxl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "set_risk.json")
DURS = [1, 2, 3, 4, 6, 8, 10]
ALPHAS = (0.05, 0.10, 0.20, 0.30)  # 0.30 reproduces the released set0.30 values


def strict(obj):
    """Replace NaN with None so the JSON is strict (null, not NaN)."""
    if isinstance(obj, float) and obj != obj:
        return None
    if isinstance(obj, dict):
        return {k: strict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strict(v) for v in obj]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+",
                    default=["ltn_s42", "ltn_s43", "ltn_s44"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    xva, yva, _ = ptbxl.load_norm("val")
    xte, yte, _ = ptbxl.load_norm("test")
    kv = yva.sum(1) > 0
    kt = yte.sum(1) > 0
    print("labelled: val %d/%d  test %d/%d"
          % (int(kv.sum()), len(kv), int(kt.sum()), len(kt)), flush=True)

    res = {"tags": a.tags, "n_val_labelled": int(kv.sum()),
           "n_test_labelled": int(kt.sum()), "runs": []}
    for tag in a.tags:
        model = E.loads(tag)
        run = {"tag": tag, "dur": []}
        # released values, for the 30 % and top-1 checks below
        rel = None
        p = os.path.join(ROOT, "results", "eval_%s.json" % tag)
        if os.path.exists(p):
            rel = {(r["t"] // 100): r for r in json.load(open(p))["dur"]}
        for d in DURS:
            pv = E.probs(model, xva, d * 100)
            pt = E.probs(model, xte, d * 100)
            row = {"t_s": d, "risk_set": {}, "check": {}}
            for alpha in ALPHAS:
                tc = M.risk_threshold(yva[kv], pv[kv], alpha)
                rep = M.risk_report(yte[kt], pt[kt], tc)
                rep["n_reported"] = int(round(rep["coverage"] * int(kt.sum())))
                row["risk_set"]["%.2f" % alpha] = rep
            if rel is not None and d in rel:
                old = rel[d]["risk"]["set0.30"]
                new = row["risk_set"]["0.30"]
                row["check"]["set0.30_max_abs_diff"] = max(
                    abs(old["coverage"] - new["coverage"]),
                    abs(old["error"] - new["error"]),
                    abs(old["threshold"] - new["threshold"]))
                # top-1 at 10 %: same probabilities, released threshold
                t1 = rel[d]["risk"]["0.10"]["threshold"]
                now = M.top1_report(yte[kt], pt[kt], t1)
                row["check"]["top1_10_max_abs_diff"] = max(
                    abs(rel[d]["risk"]["0.10"]["coverage"] - now["coverage"]),
                    abs(rel[d]["risk"]["0.10"]["error"] - now["error"]))
            run["dur"].append(row)
            s = " ".join(
                "a%.0f%% t=%.2f cov=%.3f err=%s size=%.2f"
                % (alpha * 100, row["risk_set"]["%.2f" % alpha]["threshold"],
                   row["risk_set"]["%.2f" % alpha]["coverage"],
                   ("%.3f" % row["risk_set"]["%.2f" % alpha]["error"])
                   if row["risk_set"]["%.2f" % alpha]["error"] == row["risk_set"]["%.2f" % alpha]["error"]
                   else "nan ",
                   row["risk_set"]["%.2f" % alpha]["set_size"])
                for alpha in (0.05, 0.10, 0.20, 0.30))
            print("%s %4.1f s  %s" % (tag, d, s), flush=True)
        res["runs"].append(run)

    with open(OUT, "w") as f:
        json.dump(strict(res), f, indent=1)
    print("wrote", OUT)

    print("\nmean over seeds (coverage / error / set size):")
    for d in DURS:
        cells = []
        for alpha in (0.05, 0.10, 0.20, 0.30):
            cov, err, size = [], [], []
            for run in res["runs"]:
                r = [x for x in run["dur"] if x["t_s"] == d][0]["risk_set"]["%.2f" % alpha]
                cov.append(r["coverage"]); err.append(r["error"]); size.append(r["set_size"])
            e = [v for v in err if v == v]
            cells.append("%.0f%%: %.3f / %s / %.2f"
                         % (alpha * 100, np.mean(cov),
                            ("%.3f" % np.mean(e)) if e else "nan ",
                            np.mean(size)))
        print("%4.1f s  %s" % (d, "   ".join(cells)))
    worst = max((row["check"].get(k, 0.0) for run in res["runs"]
                 for row in run["dur"] for k in row["check"]), default=0.0)
    print("max |recomputed - released| over set0.30 and top-1 10%% checks: %.2e" % worst)


if __name__ == "__main__":
    main()
