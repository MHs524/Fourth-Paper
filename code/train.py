"""Train the duration-agnostic, lead-masked ECG classifier on PTB-XL.

Key idea: one model sees random windows of 0.8-10 s and random lead subsets.
At test time the same weights run on any duration and any lead subset.

Usage (CPU):
    py -3.9 code/train.py --tag ltn_s42 --seed 42 --epochs 20
    py -3.9 code/train.py --tag fixed_s42 --seed 42 --fixed_duration
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import ptbxl
from models import LeadTemporalNet, n_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")


def sample_leads(rng: np.random.Generator, p_full: float = 0.5) -> np.ndarray:
    if rng.random() < p_full:
        return np.ones(12, dtype=np.float32)
    k = int(rng.integers(1, 13))
    m = np.zeros(12, dtype=np.float32)
    m[rng.choice(12, size=k, replace=False)] = 1.0
    # lead I is the most common wearable lead: keep it half of the time
    if rng.random() < 0.5:
        m[0] = 1.0
    return m


def make_batch(sig, y, idx, t, rng, p_full=0.5, augment=True):
    n = len(idx)
    x = np.empty((n, 12, t), dtype=np.float32)
    lm = np.empty((n, 12), dtype=np.float32)
    for j, i in enumerate(idx):
        start = int(rng.integers(0, sig.shape[-1] - t + 1))
        seg = sig[i, :, start:start + t]
        if augment:
            if rng.random() < 0.5:
                seg = -seg * float(rng.uniform(0.9, 1.1))
            if rng.random() < 0.3:
                seg = seg + rng.normal(0, 0.05, size=seg.shape).astype(np.float32)
        x[j] = seg
        lm[j] = sample_leads(rng, p_full)
    x *= lm[:, :, None]
    return torch.from_numpy(x), torch.from_numpy(lm), torch.from_numpy(y[idx])


@torch.no_grad()
def predict(model, sig, idx, t, leads=None, batch=128):
    model.eval()
    probs = np.zeros((len(idx), 5), dtype=np.float32)
    for s in range(0, len(idx), batch):
        sl = idx[s:s + batch]
        x = torch.from_numpy(sig[sl][:, :, :t].copy())
        lm = torch.ones(len(sl), 12)
        if leads is not None:
            lm.zero_()
            lm[:, leads] = 1.0
            x = x * lm[:, :, None]
        p = torch.sigmoid(model(x, lm)).numpy()
        probs[s:s + len(sl)] = p
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ltn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min_dur", type=float, default=0.8)
    ap.add_argument("--max_dur", type=float, default=10.0)
    ap.add_argument("--p_full_leads", type=float, default=0.5)
    ap.add_argument("--fixed_duration", action="store_true",
                    help="ablation: train on 10 s windows only")
    ap.add_argument("--no_lead_dropout", action="store_true",
                    help="ablation: train with all 12 leads only")
    ap.add_argument("--mean_pool", action="store_true",
                    help="ablation: mean pooling over time instead of attention")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(OUT, "checkpoints"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    xtr, ytr, _ = ptbxl.load_norm("train")
    xva, yva, _ = ptbxl.load_norm("val")
    print("train", xtr.shape, "val", xva.shape, flush=True)

    model = LeadTemporalNet(width=a.width, pool="mean" if a.mean_pool else "attn")
    print("params", n_params(model), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epochs * (len(xtr) // a.batch + 1))
    lossf = nn.BCEWithLogitsLoss()

    n_tr = len(xtr)
    durs = [1, 2, 3, 5, 8, 10]
    log = []
    best = -1.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_tr)
        tot, nb = 0.0, 0
        for s in range(0, n_tr - a.batch, a.batch):
            idx = perm[s:s + a.batch]
            if a.fixed_duration:
                t = 1000
            else:
                t = int(round(rng.uniform(a.min_dur, a.max_dur) * 100))
            x, lm, y = make_batch(xtr, ytr, idx, t, rng,
                                  p_full=1.0 if a.no_lead_dropout else a.p_full_leads)
            out = model(x, lm)
            loss = lossf(out, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        # quick validation curve (fixed 10 s, all leads)
        aucs = {}
        for d in durs:
            p = predict(model, xva, np.arange(len(xva)), d * 100)
            aucs[d] = float(np.mean([
                _auc(yva[:, k], p[:, k]) for k in range(5)]))
        mean_auc = float(np.mean(list(aucs.values())))
        log.append({"epoch": ep, "loss": tot / max(nb, 1),
                    "val_auc": aucs, "sec": round(time.time() - t0, 1)})
        print("ep %d loss %.4f auc %s %.0fs" % (
            ep, tot / nb, " ".join("%d:%.3f" % (d, aucs[d]) for d in durs),
            time.time() - t0), flush=True)
        torch.save({"state": model.state_dict(), "cfg": vars(a)},
                   os.path.join(OUT, "checkpoints", a.tag + "_last.pt"))
        if mean_auc > best:
            best = mean_auc
            torch.save({"state": model.state_dict(), "cfg": vars(a)},
                       os.path.join(OUT, "checkpoints", a.tag + ".pt"))

    with open(os.path.join(OUT, "logs", a.tag + "_train.json"), "w") as f:
        json.dump({"args": vars(a), "epochs": log, "best_val_auc": best}, f, indent=1)


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return roc_auc_score(y, p)


if __name__ == "__main__":
    main()
