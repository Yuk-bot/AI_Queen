"""
Decompose a QUEEN audit log into its cost components.

The headline false-positive rate hides three different things, and they have
different causes and different fixes:

  out_of_region   the query's 2-D feature is farther from its class center than
                  the class's average distance (Cond. A). Defended by feature
                  perturbation. This is a *distribution* property: it does not
                  depend on t or r, so no threshold tuning removes it.
  overlap         the query is inside the sensitive region but lands within r
                  of an earlier query for the same class. Treated as a repeat
                  and answered honestly. Grows with r.
  reversed        the class's CQS crossed t and the answer was gradient-reversed.
                  Grows with the number of *distinct* in-region queries.

Latency is reported per action because the tail matters: a benign user who only
ever hits `clean` never sees the p99 of `gradient_reverse`.

Usage:
    python evals/analyze_audit.py logs/benign_balanced_t0.2_r0.068485.csv
    python evals/analyze_audit.py logs/*.csv --csv-out logs/summary.csv
"""

import argparse
import csv
import glob
import os
import sys
from collections import Counter, defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def load(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["in_region"] = row["in_region"] == "1"
        row["overlap"] = row["overlap"] == "1"
        row["latency_ms"] = float(row["latency_ms"])
        row["cqs_after"] = float(row["cqs_after"])
        row["cqs_before"] = float(row["cqs_before"])
        row["pred"] = int(row["pred"])
        row["query_index"] = int(row["query_index"])
    return rows


def analyze(path):
    rows = load(path)
    if not rows:
        return None

    n = len(rows)
    actions = Counter(r["action"] for r in rows)
    in_region = sum(1 for r in rows if r["in_region"])
    out_of_region = n - in_region
    overlap = sum(1 for r in rows if r["overlap"])

    lat_by_action = defaultdict(list)
    for r in rows:
        lat_by_action[r["action"]].append(r["latency_ms"])

    # CQS trajectory: first query index at which each class crosses its own
    # maximum, useful for seeing how concentrated the coverage is.
    per_class = defaultdict(int)
    for r in rows:
        per_class[r["pred"]] += 1

    crossing = {}
    for r in rows:
        if r["action"] == "gradient_reverse" and r["pred"] not in crossing:
            crossing[r["pred"]] = r["query_index"]

    final = rows[-1]
    return {
        "log": os.path.basename(path),
        "n": n,
        "honest": actions["clean"],
        "perturb": actions["feature_perturb"],
        "reverse": actions["gradient_reverse"],
        "fpr": round(1.0 - actions["clean"] / n, 4),
        "out_of_region": out_of_region,
        "out_of_region_frac": round(out_of_region / n, 4),
        "in_region": in_region,
        "overlap": overlap,
        "overlap_frac_of_in_region": round(overlap / in_region, 4) if in_region else 0.0,
        "distinct_sensitive": in_region - overlap,
        "max_cqs": round(max(r["cqs_after"] for r in rows), 4),
        "n_honest_sensitive": int(final["n_honest"]),
        "n_reversed_total": int(final["n_reversed"]),
        "classes_queried": len(per_class),
        "classes_reversed": len(crossing),
        "first_reverse_at": min(crossing.values()) if crossing else None,
        "lat": {
            action: {
                "n": len(vals),
                "p50": round(percentile(vals, 0.50), 2),
                "p95": round(percentile(vals, 0.95), 2),
                "p99": round(percentile(vals, 0.99), 2),
                "max": round(max(vals), 2),
            }
            for action, vals in sorted(lat_by_action.items())
        },
        "per_class_counts": dict(sorted(per_class.items())),
    }


def print_report(res):
    print(f"\n{res['log']}   n={res['n']}")
    print(f"  actions           clean={res['honest']}  perturb={res['perturb']}  reverse={res['reverse']}")
    print(f"  false positive    {res['fpr']:.3f}")
    print(f"  -- decomposition ---------------------------------------------")
    print(f"  out of region     {res['out_of_region']:5d}  ({res['out_of_region_frac']:.3f})  <- Cond. A, t/r independent")
    print(f"  in region         {res['in_region']:5d}")
    print(f"    overlapping     {res['overlap']:5d}  ({res['overlap_frac_of_in_region']:.3f} of in-region)  <- adds no coverage")
    print(f"    distinct        {res['distinct_sensitive']:5d}  <- the only queries that add coverage")
    print(f"  -- coverage --------------------------------------------------")
    print(f"  max CQS           {res['max_cqs']:.4f}")
    print(f"  classes reversed  {res['classes_reversed']} / {res['classes_queried']} queried")
    print(f"  first reverse at  query {res['first_reverse_at']}")
    print(f"  -- latency by action (ms) ------------------------------------")
    for action, lat in res["lat"].items():
        print(f"  {action:<16} n={lat['n']:<5} p50={lat['p50']:>6.2f}  p95={lat['p95']:>6.2f}  "
              f"p99={lat['p99']:>6.2f}  max={lat['max']:>6.2f}")
    print(f"  -- queries per predicted class -------------------------------")
    print("  " + "  ".join(f"{c}:{n}" for c, n in res["per_class_counts"].items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="audit CSV path(s); globs allowed")
    parser.add_argument("--csv-out", default=None, help="write one summary row per log")
    args = parser.parse_args()

    paths = []
    for pattern in args.logs:
        matched = glob.glob(pattern)
        paths.extend(matched if matched else [pattern])
    paths = [p for p in dict.fromkeys(paths) if os.path.exists(p)]
    if not paths:
        raise SystemExit("no audit logs matched")

    results = []
    for path in paths:
        res = analyze(path)
        if res is None:
            print(f"{path}: empty")
            continue
        results.append(res)
        print_report(res)

    if args.csv_out:
        fields = [
            "log", "n", "fpr", "honest", "perturb", "reverse",
            "out_of_region", "out_of_region_frac", "in_region", "overlap",
            "overlap_frac_of_in_region", "distinct_sensitive",
            "max_cqs", "classes_queried", "classes_reversed", "first_reverse_at",
        ]
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"\nsummary written to {args.csv_out}")


if __name__ == "__main__":
    main()
