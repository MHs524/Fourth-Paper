"""PTB-XL loading and cache building.

The archive holds one WFDB record per ECG in records100/<folder>/<id>_lr.dat.
Each record is 12 leads x 1000 samples at 100 Hz, stored as little-endian
int16 with gain 1000.  We read the .dat files directly (much faster than
wfdb.rdrecord on 21k files) and keep one float16 array in memory-mapped form.

Files created in data/:
    ptbxl100.npy        (N, 12, 1000) float16, signal in mV
    ptbxl100_stats.npy  (N, 12, 2) float32, per-lead median and IQR
    ptbxl_index.csv     ecg_id, fold, patient_id, age, sex, five labels
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "ptbxl")
CACHE = os.path.join(DATA, "ptbxl100.npy")
STATS = os.path.join(DATA, "ptbxl100_stats.npy")
INDEX = os.path.join(DATA, "ptbxl_index.csv")

FS = 100
N_SAMP = 1000
CLASSES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS: List[str] = ["I", "II", "III", "aVR", "aVL", "aVF",
                    "V1", "V2", "V3", "V4", "V5", "V6"]

# fold-based split used by the PTB-XL authors (patient-wise)
TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLD = 9
TEST_FOLD = 10


def _read_header(path: str) -> Tuple[int, int, float]:
    with open(path) as f:
        first = f.readline().split()
    n_sig = int(first[1])
    n_samp = int(first[3])
    gain = 1000.0
    for line in open(path):
        if line.startswith("#"):
            m = re.search(r"([-\d.]+)\s*/\s*\(([-\d.]+)\s*mV\)", line)
            if m:
                gain = float(m.group(2))
                break
    return n_sig, n_samp, gain


def read_record(rec_path_no_ext: str) -> np.ndarray:
    """Return (12, 1000) float32 in mV."""
    n_sig, n_samp, gain = _read_header(rec_path_no_ext + ".hea")
    raw = np.fromfile(rec_path_no_ext + ".dat", dtype="<i2")
    raw = raw[: n_sig * n_samp].reshape(n_samp, n_sig).T
    return (raw / gain).astype(np.float32)


def five_labels(scp_codes: Dict[str, float], scp: pd.DataFrame) -> np.ndarray:
    y = np.zeros(len(CLASSES), dtype=np.float32)
    for code, lik in scp_codes.items():
        if code not in scp.index:
            continue
        row = scp.loc[code]
        diag = row.get("diagnostic", 0)
        if pd.isna(diag) or int(diag) != 1:
            continue
        cls = row.get("diagnostic_class")
        if isinstance(cls, str) and cls in CLASSES and lik >= 0:
            y[CLASSES.index(cls)] = 1.0
    return y


def build(force: bool = False, limit: int = 0) -> None:
    """Read all records100 files once and store the cache."""
    if os.path.exists(CACHE) and os.path.exists(STATS) and not force:
        print("cache exists:", CACHE)
        return
    meta = pd.read_csv(os.path.join(RAW, "ptbxl_database.csv"), index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(eval)
    scp = pd.read_csv(os.path.join(RAW, "scp_statements.csv"), index_col=0)
    if limit:
        meta = meta.head(limit)

    n = len(meta)
    arr = np.lib.format.open_memmap(CACHE + ".tmp", mode="w+",
                                   dtype=np.float16, shape=(n, 12, N_SAMP))
    stats = np.zeros((n, 12, 2), dtype=np.float32)
    rows = []
    for i, (eid, r) in enumerate(meta.iterrows()):
        rec = os.path.join(RAW, r["filename_lr"])  # filename_lr starts with records100/
        sig = read_record(rec)
        arr[i] = sig.astype(np.float16)
        stats[i, :, 0] = np.median(sig, axis=1)
        stats[i, :, 1] = (np.percentile(sig, 75, axis=1)
                          - np.percentile(sig, 25, axis=1))
        y = five_labels(r["scp_codes"], scp)
        rows.append({"ecg_id": eid, "fold": int(r["strat_fold"]),
                     "patient_id": int(r["patient_id"]),
                     "age": float(r["age"]) if not pd.isna(r["age"]) else np.nan,
                     "sex": r["sex"],
                     **{c: int(y[k]) for k, c in enumerate(CLASSES)}})
        if (i + 1) % 2000 == 0:
            print("  %d / %d" % (i + 1, n), flush=True)
    arr.flush()
    del arr
    os.replace(CACHE + ".tmp", CACHE)
    np.save(STATS, stats)
    pd.DataFrame(rows).to_csv(INDEX, index=False)
    print("wrote", CACHE, "and", INDEX)


def _rows(split: str) -> np.ndarray:
    idx = pd.read_csv(INDEX)
    folds = {"train": TRAIN_FOLDS, "val": (VAL_FOLD,), "test": (TEST_FOLD,),
             "all": tuple(range(1, 11))}[split]
    return np.where(idx["fold"].isin(folds).values)[0]


def load(split: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (signals float32 (N,12,1000), labels (N,5) float32, patient ids)."""
    idx = pd.read_csv(INDEX)
    rows = _rows(split)
    sig = np.load(CACHE, mmap_mode="r")[rows].astype(np.float32)
    y = idx.loc[idx.index[rows], CLASSES].values.astype(np.float32)
    pid = idx.loc[idx.index[rows], "patient_id"].values
    return sig, y, pid


def load_norm(split: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalised signals (float32) plus labels and patient ids.

    Each lead is centred on its median and divided by its inter-quartile
    range, computed over the full 10 s record before any cropping.
    """
    idx = pd.read_csv(INDEX)
    rows = _rows(split)
    sig = np.load(CACHE, mmap_mode="r")[rows].astype(np.float32)
    st = np.load(STATS)[rows]
    scale = np.maximum(st[:, :, 1], 0.02)[:, :, None]
    sig = (sig - st[:, :, 0:1]) / scale
    np.clip(sig, -8.0, 8.0, out=sig)
    y = idx.loc[idx.index[rows], CLASSES].values.astype(np.float32)
    pid = idx.loc[idx.index[rows], "patient_id"].values
    return sig, y, pid


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    build(force=a.force, limit=a.limit)
