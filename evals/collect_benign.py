"""
Rebuild the benign-side (E5) tables from the JSON sidecars.

`evals/benign_streams.py` writes one `benign_<stream>_t<t>_r<r><tag>.json` per
stream. The write-up needs three suites of them (batch=1, batch=32, the full
10 000-image stream), and copying nine sets of numbers into markdown by hand is
how a table ends up disagreeing with its own artifact.

Usage:
    python evals/benign_streams.py --stream all --per-class 100 --r-frac 0.05 --tag _spec
    python evals/collect_benign.py
    python evals/collect_benign.py --tag _spec
"""

import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG

NAME = re.compile(r"^benign_(?P<stream>.+?)_t(?P<t>[0-9.eE+-]+)_r(?P<r>[0-9.eE+-]+)"
                  r"(?P<tag>.*)\.json$")
COLUMNS = ["stream", "n", "fpr", "honest", "perturb", "reverse", "util",
           "util0", "drift", "first", "classes", "max_cqs",
           "p50", "p95", "p99", "b_p50", "b_p95", "b_p99"]


def load(paths):
    rows = []
    for path in paths:
        match = NAME.match(os.path.basename(path))
        if not match:
            continue
        with open(path, encoding="utf-8") as fh:
            try:
                row = json.load(fh)
            except json.JSONDecodeError:
                print(f"skip unreadable {path}")
                continue
        batch = row.get("latency", {}).get("batch_per_query", {})
        rows.append({
            "tag": match.group("tag"),
            "file": os.path.basename(path),
            "stream": row["stream"],
            "n": row["n"],
            "fpr": row["false_positive_rate"],
            "honest": row["honest"],
            "perturb": row["feature_perturb"],
            "reverse": row["gradient_reverse"],
            "util": row["utility"],
            "util0": row["utility_clean"],
            "drift": row["mean_l1_drift"],
            "first": row["first_crossing"],
            "classes": row["classes_crossed"],
            "max_cqs": row["max_cqs"],
            "p50": row["latency"]["p50"],
            "p95": row["latency"]["p95"],
            "p99": row["latency"]["p99"],
            "b_p50": batch.get("p50", ""),
            "b_p95": batch.get("p95", ""),
            "b_p99": batch.get("p99", ""),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default=CFG.LOG_DIR)
    parser.add_argument("--tag", default=None,
                        help="only one suite (default: every sidecar found)")
    parser.add_argument("--out", default=os.path.join(CFG.LOG_DIR, "benign_summary.csv"))
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.logs, "benign_*.json")))
    rows = load(paths)
    if args.tag is not None:
        rows = [r for r in rows if r["tag"] == args.tag]
    if not rows:
        raise SystemExit("no benign sidecars matched")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["tag"] + COLUMNS + ["file"])
        writer.writeheader()
        writer.writerows(rows)

    for tag in sorted({r["tag"] for r in rows}):
        group = [r for r in rows if r["tag"] == tag]
        print(f"\n=== tag {tag or '(default)'} ===")
        print(f"{'stream':<9} {'n':>6} {'FPR':>6} {'honest':>7} {'pert':>6} "
              f"{'rev':>5} {'util':>6} {'util0':>6} {'drift':>6} {'1st':>6} "
              f"{'cls':>4} {'maxCQS':>7} {'p50':>6} {'p95':>6} {'p99':>6}")
        for r in sorted(group, key=lambda x: x["stream"]):
            print(f"{r['stream']:<9} {r['n']:>6} {r['fpr']:>6.3f} {r['honest']:>7} "
                  f"{r['perturb']:>6} {r['reverse']:>5} {r['util']:>6.3f} "
                  f"{r['util0']:>6.3f} {r['drift']:>6.3f} "
                  f"{str(r['first']):>6} {r['classes']:>4} {r['max_cqs']:>7.4f} "
                  f"{r['p50']:>6.2f} {r['p95']:>6.2f} {r['p99']:>6.2f}")
            if r["b_p50"] != "":
                print(f"{'':<9} {'':>6} batch per-query wait "
                      f"p50={r['b_p50']} p95={r['b_p95']} p99={r['b_p99']} ms")

    print(f"\n{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
