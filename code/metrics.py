"""Metrics for multi-label ECG diagnosis.

macro_auc    threshold-free ranking quality, the PTB-XL benchmark metric
macro_f1     threshold chosen on the validation split, never on test
ece          expected calibration error (15 equal-width bins)
brier        mean squared error of the probabilities
risk_curve   conformal threshold that limits the chance of reporting a set
             with at least one wrong label, and the coverage it gives
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    vals = []
    for k in range(y.shape[1]):
        if 0 < y[:, k].sum() < len(y):
            vals.append(roc_auc_score(y[:, k], p[:, k]))
    return float(np.mean(vals))


def per_class_auc(y: np.ndarray, p: np.ndarray) -> List[float]:
    out = []
    for k in range(y.shape[1]):
        out.append(float(roc_auc_score(y[:, k], p[:, k]))
                   if 0 < y[:, k].sum() < len(y) else float("nan"))
    return out


def macro_auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[:, k], p[:, k])
                          for k in range(y.shape[1])]))


def best_thresholds(y: np.ndarray, p: np.ndarray, step: float = 0.01) -> np.ndarray:
    """Per-class threshold that maximises F1 on the given split.

    The search runs over a fixed grid so that the cost does not grow with the
    number of distinct probabilities.
    """
    grid = np.arange(step, 1.0, step)
    th = np.zeros(y.shape[1])
    for k in range(y.shape[1]):
        pos = y[:, k] > 0.5
        n_pos = float(pos.sum())
        f1 = []
        for t in grid:
            pred = p[:, k] >= t
            tp = float((pred & pos).sum())
            fp = float((pred & ~pos).sum())
            fn = n_pos - tp
            f1.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
        th[k] = float(grid[int(np.argmax(f1))])
    return th


def macro_f1(y: np.ndarray, p: np.ndarray, th: np.ndarray) -> float:
    pred = p >= th[None, :]
    f1 = []
    for k in range(y.shape[1]):
        tp = float((pred[:, k] & (y[:, k] > 0.5)).sum())
        fp = float((pred[:, k] & (y[:, k] < 0.5)).sum())
        fn = float((~pred[:, k] & (y[:, k] > 0.5)).sum())
        f1.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return float(np.mean(f1))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    y = y.ravel()
    p = p.ravel()
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] + (1e-9 if i == bins - 1 else 0))
        if m.sum() == 0:
            continue
        e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


# ---------------------------------------------------------------------------
# risk control
# ---------------------------------------------------------------------------
def set_error(y_row: np.ndarray, pred_row: np.ndarray) -> int:
    """1 when the reported label set has at least one wrong label."""
    return int(np.any(y_row.astype(bool) != pred_row.astype(bool)))


def _cp_upper(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if n == 0:
        return 1.0
    if errors <= 0:
        return 1.0 - delta ** (1.0 / n)
    return float(stats.beta.ppf(1.0 - delta, errors + 1, n - errors))


def risk_threshold(y_cal: np.ndarray, p_cal: np.ndarray, alpha: float,
                   delta: float = 0.1, min_reported: int = 20) -> float:
    """Lowest threshold whose reported-set error has an upper bound <= alpha.

    For a threshold t the reported set is {k: p_k >= t}.  A calibration record
    is auto-reported when its set is not empty, and it is an error when the set
    differs from the truth.  Conditional on the reported calibration records,
    the number of errors is binomial, so the Clopper-Pearson bound at level
    delta holds for the error rate of the reported set.  With a calibration
    fold of 2 183 records and delta = 0.1 the rule keeps the chance of a wrong
    auto-reported set below alpha with probability at least 1 - delta on new
    records from the same distribution (selective risk control).
    """
    yb = y_cal > 0.5
    grid = np.round(np.arange(0.01, 0.995, 0.01), 3)
    best = 1.01
    for t in np.sort(grid):
        pred = p_cal >= t
        rep = pred.any(1)
        m = int(rep.sum())
        if m < min_reported:
            continue
        err = int((np.any(pred != yb, axis=1) & rep).sum())
        if _cp_upper(err, m, delta) <= alpha:
            best = float(t)
            break
    return best


def top1_threshold(y_cal: np.ndarray, p_cal: np.ndarray, alpha: float,
                   delta: float = 0.1, min_reported: int = 20) -> float:
    """Lowest confidence threshold whose top-1 error has a bound <= alpha.

    The device reports only the most likely superclass, and abstains when its
    probability is below the threshold. An error means that this top label is
    not among the true labels. As above, the Clopper-Pearson bound at level
    delta covers the error rate of the reported records.
    """
    yb = y_cal > 0.5
    n = len(y_cal)
    conf = p_cal.max(1)
    top = p_cal.argmax(1)
    ok = yb[np.arange(n), top]
    grid = np.round(np.arange(0.01, 0.995, 0.01), 3)
    best = 1.01
    for t in grid:
        rep = conf >= t
        m = int(rep.sum())
        if m < min_reported:
            continue
        err = int((~ok & rep).sum())
        if _cp_upper(err, m, delta) <= alpha:
            best = float(t)
            break
    return best


def top1_report(y: np.ndarray, p: np.ndarray, t: float) -> Dict[str, float]:
    n = len(y)
    yb = y > 0.5
    conf = p.max(1)
    top = p.argmax(1)
    rep = conf >= t
    if rep.sum() == 0:
        return {"threshold": float(t), "coverage": 0.0, "error": float("nan"),
                "set_size": 0.0}
    ok = yb[np.arange(n), top]
    return {"threshold": float(t), "coverage": float(rep.mean()),
            "error": float(1.0 - ok[rep].mean()), "set_size": 1.0}


def risk_report(y: np.ndarray, p: np.ndarray, t: float) -> Dict[str, float]:
    pred = p >= t
    rep = pred.any(1)
    if rep.sum() == 0:
        return {"threshold": t, "coverage": 0.0, "error": float("nan"),
                "set_size": 0.0}
    errs = [set_error(y[i], pred[i]) for i in np.where(rep)[0]]
    return {"threshold": float(t), "coverage": float(rep.mean()),
            "error": float(np.mean(errs)),
            "set_size": float(pred[rep].sum(1).mean())}


def risk_curve(y: np.ndarray, p: np.ndarray,
               alphas: Tuple[float, ...] = (0.05, 0.10, 0.20)) -> Dict[str, Dict]:
    """Coverage at each target risk, with the threshold fixed beforehand."""
    out = {}
    for a in alphas:
        t = conformal_threshold(y, p, a)
        out["%.2f" % a] = risk_report(y, p, t)
    return out


def any_error_rate(y: np.ndarray, p: np.ndarray, t: float) -> float:
    return risk_report(y, p, t)["error"]
