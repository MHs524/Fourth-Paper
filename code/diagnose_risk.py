"""Print how the reported-set error changes with the threshold.

Used to see whether a risk target can be met at all, and what coverage it
gives. Reads nothing but the cached signals and one checkpoint.

    py -3.9 code/diagnose_risk.py --tag ltn_s42
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import evaluate as E
import metrics as M
import ptbxl

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="ltn_s42")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)

model = E.loads(a.tag)
xva, yva, _ = ptbxl.load_norm("val")
xte, yte, _ = ptbxl.load_norm("test")
pv = E.probs(model, xva, 1000)
pt = E.probs(model, xte, 1000)
kv = yva.sum(1) > 0
kt = yte.sum(1) > 0
print("labelled: val %d/%d  test %d/%d" % (kv.sum(), len(kv), kt.sum(), len(kt)))
print("labels per labelled record, val: %.2f" % yva[kv].sum(1).mean())

for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
    rv = M.risk_report(yva[kv], pv[kv], t)
    rt = M.risk_report(yte[kt], pt[kt], t)
    print("t=%.2f  val cov %.3f err %.3f | test cov %.3f err %.3f size %.2f"
          % (t, rv["coverage"], rv["error"], rt["coverage"], rt["error"],
             rt["set_size"]))

for alpha in (0.05, 0.10, 0.20, 0.30):
    th = M.risk_threshold(yva[kv], pv[kv], alpha)
    r = M.risk_report(yte[kt], pt[kt], th)
    print("alpha=%.2f -> t=%.3f test cov %.3f err %.3f"
          % (alpha, th, r["coverage"], r["error"]))
