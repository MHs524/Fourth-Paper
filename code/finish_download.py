"""Finish a slow PTB-XL download by splitting the missing bytes into many
small ranges and fetching them in parallel.

It works on the 12 part files that code/download_data.py leaves behind and
then joins them into data/ptbxl.zip.

    py -3.9 code/finish_download.py --workers 48 --chunk_mb 2
"""
from __future__ import annotations

import argparse
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

URL = ("https://physionet.org/static/published-projects/ptb-xl/"
       "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "ptbxl.zip")
PARTS = 12


KNOWN_SIZE = 1839504686


def remote_size():
    for _ in range(20):
        try:
            r = requests.head(URL, allow_redirects=True, timeout=60)
            r.raise_for_status()
            return int(r.headers["Content-Length"])
        except Exception as e:
            print("  size lookup failed: %s" % e, flush=True)
            time.sleep(3)
    print("  using known size", flush=True)
    return KNOWN_SIZE


def fetch(job):
    path, off, lo, hi = job
    for attempt in range(40):
        try:
            headers = {"Range": "bytes=%d-%d" % (lo, hi)}
            r = requests.get(URL, headers=headers, stream=True, timeout=(30, 60))
            r.raise_for_status()
            data = r.content
            with open(path, "r+b") as f:
                f.seek(off)
                f.write(data)
            return len(data)
        except Exception:
            time.sleep(2)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk_mb", type=float, default=2.0)
    a = ap.parse_args()

    size = remote_size()
    step = size // PARTS
    chunk = int(a.chunk_mb * 1e6)
    jobs = []
    for i in range(PARTS):
        s = i * step
        e = size - 1 if i == PARTS - 1 else (i + 1) * step - 1
        path = os.path.join(DATA, "part%02d.bin" % i)
        have = os.path.getsize(path) if os.path.exists(path) else 0
        want = e - s + 1
        if have < want:
            for off in range(have, want, chunk):
                lo = s + off
                jobs.append((path, off, lo, min(s + off + chunk - 1, e)))
    print("missing jobs:", len(jobs), flush=True)
    if not jobs:
        print("nothing to fetch", flush=True)
        return
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, n in enumerate(ex.map(fetch, jobs)):
            if (k + 1) % 8 == 0:
                print("  %d / %d  %.0f s" % (k + 1, len(jobs), time.time() - t0),
                      flush=True)

    with open(OUT, "wb") as out:
        for i in range(PARTS):
            with open(os.path.join(DATA, "part%02d.bin" % i), "rb") as f:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    out.write(b)
    print("joined %.2f GB" % (os.path.getsize(OUT) / 1e9), flush=True)
    ok = zipfile.ZipFile(OUT).testzip() is None
    print("zip OK" if ok else "ZIP CORRUPT", flush=True)


if __name__ == "__main__":
    main()
