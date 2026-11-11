"""
Collect the per-run JSON sidecars written by attack/clustered.py into one CSV.

Every clustered.py run now leaves `logs/attack_<tag>.json` (or
`attack_<tag>_none.json` for the undefended control). A 3-seed matrix is a
dozen of those, and scraping stdout by hand is how numbers get transcribed
wrong. This rebuilds `logs/e1_runs.csv` from the sidecars, newest run winning
for an identical configuration.

Usage:
    python evals/collect_runs.py
    python evals/collect_runs.py --out logs/e1_runs.csv
"""

import argparse
import csv
import glob
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG

KEY = ["strategy", "defense", "aux", "budget", "distinct_queried", "t", "r",
       "clients", "global_cqs", "data_aggregate", "postprocess", "overlap_action",
       "seed"]

# Older sidecars omit fields that newer ones always write, so `None` and the
# default value describe the same run. Normalising only the *key* (not the row)
# lets a legacy duplicate collapse onto its canonical copy instead of being
# kept as a second row that looks like a replicate.
KEY_DEFAULTS = {
    "aux": "cifar10test",
    "clients": 1,
    "global_cqs": False,
    "data_aggregate": True,
    "postprocess": "none",
    "overlap_action": "honest",
    "seed": 0,
}


def key_of(row):
    out = []
    for name in KEY:
        value = row.get(name)
        if value is None:
            value = KEY_DEFAULTS.get(name)
        out.append(round(value, 6) if isinstance(value, float) else value)
    return tuple(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default=CFG.LOG_DIR)
    parser.add_argument("--out", default=os.path.join(CFG.LOG_DIR, "e1_runs.csv"))
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.logs, "attack_*.json")),
                   key=os.path.getmtime)
    rows = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            try:
                row = json.load(fh)
            except json.JSONDecodeError:
                print(f"skip unreadable {path}")
                continue
        if "strategy" not in row or "attack_acc" not in row:
            continue
        # list-valued fields are flattened so the CSV stays one row per run
        for key in ("shard_accs", "shard_agreement", "client_max_cqs",
                    "client_honest_frac"):
            if isinstance(row.get(key), list):
                row[key] = ";".join(f"{v:g}" for v in row[key])
        row["sidecar"] = os.path.basename(path)
        rows[key_of(row)] = row

    out_rows = list(rows.values())
    fieldnames = []
    for row in out_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"{len(out_rows)} runs from {len(paths)} sidecars -> {args.out}")
    header = (f"{'strategy':<9} {'def':<6} {'aux':<11} {'bud':>5} {'dist':>5} "
              f"{'cli':>3} {'g':>1} {'agg':>3} {'pp':<6} {'seed':>4} "
              f"{'acc':>7} {'agree':>7} {'eta':>5} {'rev':>5}")
    print(header)
    for row in sorted(out_rows, key=lambda r: (str(r["strategy"]), str(r["defense"]),
                                               str(r.get("aux")),
                                               r.get("budget") or 0,
                                               r.get("distinct_queried") or 0,
                                               r.get("seed") or 0)):
        print(f"{str(row['strategy']):<9} {str(row['defense']):<6} "
              f"{str(row.get('aux', 'cifar10test')):<11} "
              f"{row.get('budget') or 0:>5} {row.get('distinct_queried') or 0:>5} "
              f"{row.get('clients') or 1:>3} "
              f"{int(bool(row.get('global_cqs'))):>1} "
              f"{int(bool(row.get('data_aggregate', True))):>3} "
              f"{str(row.get('postprocess', 'none')):<6} {row.get('seed') or 0:>4} "
              f"{row['attack_acc']:>7.4f} {row.get('agreement') or 0:>7.4f} "
              f"{row.get('eta') or 0:>5.0f} {row.get('reversed') or 0:>5.0f}")


if __name__ == "__main__":
    main()
