"""Summarise the width and mean-pooling ablations against the full model.

Reads results/eval_<tag>.json for the full model (ltn_s42..s44) and for the
nine ablation runs (width16, width64, meanpool; seeds 42..44). Prints a table
of macro-AUC at 1, 2, 3, 4 and 10 s, mean +/- s.d. over the seeds that really
exist, the seeds used, and the gap to the full model. Writes the same table
to results/ablation_summary.md.

Formatting follows make_tables.py: population s.d. (numpy std), one value
alone when only one seed exists, and "--" when no eval file exists. The Seeds
column states which seeds the row used, so a row never claims three seeds
when it has fewer.
"""

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

DURATIONS = [("1 s", 100), ("2 s", 200), ("3 s", 300), ("4 s", 400), ("10 s", 1000)]
SEEDS = [42, 43, 44]

# Label, tag prefix, parameter count when no train log is around to read it.
GROUPS = [
    ("Full model", "ltn", "37,847"),
    ("Width 16", "width16", None),
    ("Width 64", "width64", None),
    ("Mean pooling", "meanpool", None),
]


def load_eval(tag):
    path = RES / f"eval_{tag}.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aucs_at(eval_json, t_ms):
    for row in eval_json.get("dur", []):
        if int(row["t"]) == t_ms:
            return float(row["auc"])
    return None


def params_of(prefix):
    """Parameter count from the train log line 'params N', if present."""
    for seed in SEEDS:
        log = RES / "logs" / f"{prefix}_s{seed}_train.log"
        if not log.is_file():
            continue
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("params "):
                    return int(line.split()[1])
    return None


def group_values(prefix):
    """Return (cells per duration, seeds used)."""
    used, evals = [], []
    for seed in SEEDS:
        ev = load_eval(f"{prefix}_s{seed}")
        if ev is not None:
            used.append(seed)
            evals.append(ev)
    cells = []
    for _, t_ms in DURATIONS:
        vals = [v for v in (aucs_at(ev, t_ms) for ev in evals) if v is not None]
        if not vals:
            cells.append(None)
        elif len(vals) == 1:
            cells.append((vals[0], None))
        else:
            # Population s.d., the same as numpy's std() in make_tables.py.
            cells.append((st.mean(vals), st.pstdev(vals)))
    return cells, used


def fmt(cell):
    if cell is None:
        return "--"
    mean, sd = cell
    return f"{mean:.3f}" if sd is None else f"{mean:.3f} +/- {sd:.3f}"


def fmt_seeds(used):
    if not used:
        return "none (0 of 3)"
    return "%s (%d of 3)" % ("+".join(str(s) for s in used), len(used))


def fmt_gap(cell, base):
    if cell is None or base is None:
        return "n/a"
    return f"{cell[0] - base[0]:+.3f}"


def main():
    rows = []
    full = None
    for label, prefix, params in GROUPS:
        cells, used = group_values(prefix)
        if prefix == "ltn":
            full = cells
        if params is None:
            n = params_of(prefix)
            params = f"{n:,}" if n else "unknown"
        rows.append((label, params, used, cells))

    lines = [
        "# Ablation summary: width and mean pooling",
        "",
        "Macro-AUC over 2158 test records at each duration. ",
        "Mean +/- s.d. over the seeds in the Seeds column; one seed shows a ",
        "single value. ",
        "Gap = row minus the full model (width 32, attention pooling).",
        "",
        "| Model | Params | Seeds | " + " | ".join(d for d, _ in DURATIONS) + " |",
        "|---|---|---|" + "---|" * len(DURATIONS),
    ]

    for label, params, used, cells in rows:
        lines.append(
            f"| {label} | {params} | {fmt_seeds(used)} | "
            + " | ".join(fmt(c) for c in cells)
            + " |"
        )

    for label, _, _, cells in rows[1:]:
        gaps = [fmt_gap(cells[i], full[i]) for i in range(len(DURATIONS))]
        lines.append(f"| {label}: gap | | | " + " | ".join(gaps) + " |")

    text = "\n".join(lines)
    print(text)
    out = RES / "ablation_summary.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
