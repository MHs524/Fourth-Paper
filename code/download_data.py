"""Download the PTB-XL 1.0.3 archive with parallel HTTP range requests.

The PhysioNet server gives about 250 kB/s per connection, so we split the file
into N byte ranges and fetch them at the same time.

Usage:
    py -3.9 code/download_data.py              # download and join
    py -3.9 code/download_data.py --workers 8
"""
import argparse
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

URL = ("https://physionet.org/static/published-projects/ptb-xl/"
       "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "ptbxl.zip")


def total_size():
    r = requests.head(URL, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def fetch_range(args):
    idx, start, end, path = args
    have = os.path.getsize(path) if os.path.exists(path) else 0
    want = end - start + 1
    if have >= want:
        return idx, have
    for attempt in range(80):
        if have >= want:
            break
        headers = {"Range": "bytes=%d-%d" % (start + have, end)}
        try:
            with requests.get(URL, headers=headers, stream=True,
                              timeout=(30, 90)) as r:
                r.raise_for_status()
                with open(path, "ab") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        f.write(chunk)
        except Exception as e:  # network hiccup: keep the bytes and retry
            print("  part %d retry %d: %s" % (idx, attempt, e), flush=True)
            time.sleep(3)
        have = os.path.getsize(path) if os.path.exists(path) else 0
    return idx, have


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    size = total_size()
    print("remote size: %.2f GB" % (size / 1e9), flush=True)

    step = size // a.parts
    jobs = []
    for i in range(a.parts):
        s = i * step
        e = size - 1 if i == a.parts - 1 else (i + 1) * step - 1
        jobs.append((i, s, e, os.path.join(DATA, "part%02d.bin" % i)))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fetch_range, j) for j in jobs]
        while not all(f.done() for f in futs):
            time.sleep(20)
            got = sum(os.path.getsize(j[3]) for j in jobs if os.path.exists(j[3]))
            el = time.time() - t0
            print("  %.1f%%  %.2f GB  %.0f kB/s" % (100 * got / size, got / 1e9,
                                                    got / el / 1e3), flush=True)
    for f in futs:
        f.result()

    with open(OUT, "wb") as out:
        for j in jobs:
            with open(j[3], "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    print("joined: %.2f GB" % (os.path.getsize(OUT) / 1e9), flush=True)

    if zipfile.ZipFile(OUT).testzip() is None:
        print("zip OK", flush=True)
    else:
        print("ZIP CORRUPT", flush=True)
        sys.exit(1)
    for j in jobs:
        os.remove(j[3])


if __name__ == "__main__":
    main()
