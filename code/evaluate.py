"""Evaluate one checkpoint across durations, lead sets and noise levels.

Produces results/eval_<tag>.json with everything the tables and figures need:

  dur    macro-AUC / F1 / ECE and the risk-controlled coverage for every
         duration from 1 s to 10 s, all 12 leads
  leads  the same metrics for lead subsets at 10 s and at 2 s
  grid   macro-AUC for every (duration, number of leads) pair
  noise  0 dB and 10 dB added noise, duration sweep

Test probabilities are averaged over CROPS evenly spaced windows of the record.
Thresholds for F1 and the conformal level come from the validation fold only.

Usage:
    py -3.9 code/evaluate.py --ckpt results/checkpoints/ltn_s42.pt --tag ltn_s42
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import metrics as M
import ptbxl
from models import LeadTemporalNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
DURS = [1, 2, 3, 4, 6, 8, 10]
CROPS = 1
LEAD_SETS = {
    "12": list(range(12)),
    "I+II+V1+V5": [0, 1, 6, 10],
    "I+II": [0, 1],
    "I": [0],
    "II": [1],
    "V1": [6],
}


def loads(tag: str):
    ck = torch.load(os.path.join(OUT, "checkpoints", tag + ".pt"),
                    map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = LeadTemporalNet(width=cfg["width"],
                            pool="mean" if cfg.get("mean_pool") else "attn")
    model.load_state_dict(ck["state"])
    model.eval()
    return model


@torch.no_grad()
def probs(model, sig, t, leads=None, crops=CROPS, noise=0.0, seed=0):
    """Score one centred window of length t samples per record.

    A second contiguous window would see most of the same signal, so the
    duration sweep uses one window: duration then means the amount of signal
    that reaches the model.
    """
    rng = np.random.default_rng(seed)
    n = len(sig)
    acc = np.zeros((n, 5), dtype=np.float64)
    starts = [int((sig.shape[-1] - t) // 2)]
    lm = torch.ones(1, 12)
    if leads is not None:
        lm.zero_()
        lm[0, leads] = 1.0
    for start in starts:
        for s in range(0, n, 128):
            x = sig[s:s + 128, :, start:start + t].copy()
            if noise > 0:
                sd = noise * x.std(axis=-1, keepdims=True)
                x = x + rng.normal(0, 1, size=x.shape).astype(np.float32) * sd
            x = torch.from_numpy(x) * lm[:, :, None]
            acc[s:s + len(x)] += torch.sigmoid(model(x, lm.expand(len(x), 12))).numpy()
    return (acc / crops).astype(np.float32)


def block(model, xva, yva, xte, yte, t, leads=None, noise=0.0):
    pv = probs(model, xva, t, leads, noise=noise, seed=1)
    pt = probs(model, xte, t, leads, noise=noise, seed=2)
    th = M.best_thresholds(yva, pv)
    out = {
        "t": t,
        "auc": M.macro_auc(yte, pt),
        "f1": M.macro_f1(yte, pt, th),
        "auprc": M.macro_auprc(yte, pt),
        "ece": M.ece(yte, pt),
        "brier": M.brier(yte, pt),
        "val_auc": M.macro_auc(yva, pv),
        "risk": {},
    }
    # risk control only concerns records that carry at least one diagnostic
    # superclass: for a record with no label no reported set can be right, and
    # such records would cap the attainable error at about 1.9 %.
    kv = yva.sum(1) > 0
    kt = yte.sum(1) > 0
    out["n_labelled"] = int(kt.sum())
    for a in (0.05, 0.10, 0.20):
        tc = M.top1_threshold(yva[kv], pv[kv], a)
        out["risk"]["%.2f" % a] = M.top1_report(yte[kt], pt[kt], tc)
    # control of the whole label set is reported at the level it can reach
    tc = M.risk_threshold(yva[kv], pv[kv], 0.30)
    out["risk"]["set0.30"] = M.risk_report(yte[kt], pt[kt], tc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ltn_s42")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    model = loads(a.tag)
    xva, yva, _ = ptbxl.load_norm("val")
    xte, yte, _ = ptbxl.load_norm("test")
    res = {"tag": a.tag, "dur": [], "leads": [], "grid": [], "noise": []}

    for d in DURS:
        r = block(model, xva, yva, xte, yte, d * 100)
        res["dur"].append(r)
        print("dur %5.1f s  auc %.4f  f1 %.4f  cov@10%% %.3f" % (
            d, r["auc"], r["f1"], r["risk"]["0.10"]["coverage"]), flush=True)

    for name, leads in LEAD_SETS.items():
        for d in (2, 10):
            r = block(model, xva, yva, xte, yte, d * 100, leads=leads)
            r["leads"] = name
            res["leads"].append(r)
        print("leads %-12s auc %.4f" % (name, r["auc"]), flush=True)

    # coarse duration x lead-count grid for the trade-off figure
    # three random draws per lead count: one draw is too noisy, because a
    # single lead can be uninformative and a pair can be worse than one good lead
    rng = np.random.default_rng(0)
    for k in (1, 2, 3, 4, 6):
        for rep in range(3):
            leads = sorted(rng.choice(12, size=k, replace=False).tolist())
            for d in (2, 4, 6, 10):
                r = block(model, xva, yva, xte, yte, d * 100, leads=leads)
                res["grid"].append({"n_leads": k, "t": d, "auc": r["auc"],
                                    "leads": leads, "draw": rep})
        print("grid n_leads %2d done" % k, flush=True)
    for d in (2, 4, 6, 10):
        r = block(model, xva, yva, xte, yte, d * 100)
        res["grid"].append({"n_leads": 12, "t": d, "auc": r["auc"],
                            "leads": list(range(12)), "draw": 0})

    for snr in (10, 0):
        sd = 10 ** (-snr / 20.0)  # relative to the per-lead std of the crop
        for d in (2, 5, 10):
            r = block(model, xva, yva, xte, yte, d * 100, noise=sd)
            r["snr_db"] = snr
            res["noise"].append(r)
        print("noise %d dB done" % snr, flush=True)

    path = a.out or os.path.join(OUT, "eval_%s.json" % a.tag)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
