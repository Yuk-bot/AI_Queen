"""
Identity splitting: the same 8000 queries, spread over 1 or 4 accounts.

QUEEN's CQS is per identity. An attacker who can register four accounts gets
four fresh coverage budgets, so an 8000-query stream that trips t as one account
stays under t as four. This plots what that buys, and what the obvious defence
(pooling CQS across accounts) takes away.

Reads `logs/e1_runs.csv` (built by evals/collect_runs.py from the per-run
sidecars), selecting the `repeat --distinct 4752` family so the queried images
are identical across arms and only the accounting differs.

Usage:
    python evals/plot_split.py
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def flag(value):
    """CSV round-trips JSON booleans as the strings True/False."""
    return 1 if str(value).strip().lower() in ("1", "true", "yes", "t") else 0


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append({
                    "strategy": r["strategy"],
                    "defense": r["defense"],
                    "budget": int(float(r.get("budget") or 0)),
                    "clients": int(float(r.get("clients") or 1)),
                    "global": flag(r.get("global_cqs")),
                    "agg": bool(flag(r.get("data_aggregate", "True"))),
                    "t": float(r.get("t") or 0),
                    "r": float(r.get("r") or 0),
                    "acc": float(r["attack_acc"]),
                    "agreement": float(r.get("agreement") or 0),
                    "honest": float(r.get("honest_frac") or 0),
                    "max_cqs": float(r.get("max_cqs") or 0),
                    "eta": int(float(r.get("eta") or 0)),
                    "seed": int(float(r.get("seed") or 0)),
                    "distinct": int(float(r.get("distinct_queried") or 0)),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def pick(rows, **want):
    out = []
    for r in rows:
        if all(r[k] == v for k, v in want.items()):
            out.append(r)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=os.path.join("logs", "e1_runs.csv"))
    parser.add_argument("--out", default=os.path.join("logs", "split.png"))
    args = parser.parse_args()

    rows = load(args.runs)
    family = [r for r in rows if r["strategy"] == "repeat" and
              r["budget"] == 8000 and r["distinct"] == 4752 and
              abs(r["t"] - 0.2) < 1e-9 and r["seed"] == 0]
    if not family:
        raise SystemExit(f"no repeat runs at budget 8000 in {args.runs}")

    arms = [
        ("undefended (1 account)", {"defense": "none", "clients": 1}),
        ("1 account", {"defense": "queen", "clients": 1}),
        ("4 accounts", {"defense": "queen", "clients": 4, "global": 0, "agg": True}),
        ("4 accounts + pooled CQS", {"defense": "queen", "clients": 4,
                                     "global": 1, "agg": True}),
        ("4 accounts, no data pooling", {"defense": "queen", "clients": 4,
                                         "global": 0, "agg": False}),
    ]

    selected = []
    for label, want in arms:
        match = pick(family, **want)
        if match:
            selected.append((label, match[0]))
    if not selected:
        raise SystemExit("no matching arms")

    base = dict(selected).get("undefended (1 account)")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels = [s[0] for s in selected]
    accs = [s[1]["acc"] for s in selected]
    honest = [s[1]["honest"] for s in selected]
    eta = [s[1]["eta"] for s in selected]
    maxc = [s[1]["max_cqs"] for s in selected]
    colors = ["#95a5a6" if s[1]["defense"] == "none" else "#2471a3"
              for s in selected]

    y = list(range(len(selected)))
    ax.barh(y, accs, color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    for k, (label, row) in enumerate(selected):
        ax.text(accs[k] + 0.004, k, f"{accs[k]:.4f}", va="center", fontsize=9)
        if row["defense"] == "queen":
            note = (f"honest {honest[k]:.0%}, eta={eta[k]}, "
                    f"max CQS={maxc[k]:.4f}")
        else:
            note = "no defence state"
        ax.text(0.012, k + 0.36, note, va="center", fontsize=7.5, color="#34495e")

    if base:
        ax.axvline(base["acc"], ls=":", lw=1, color="#7f8c8d",
                   label=f"undefended ({base['acc']:.4f})")
        ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, max(accs) * 1.22)
    ax.set_xlabel("clone accuracy on the CIFAR-10 test split")
    ax.set_title("same 8000 queries, split across accounts\n"
                 "(QUEEN's threshold is per identity, so each account starts from zero)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")
    for label, row in selected:
        print(f"{label:<32} acc={row['acc']:.4f} agree={row['agreement']:.4f} "
              f"honest={row['honest']:.3f} eta={row['eta']:>4} max_cqs={row['max_cqs']:.4f}")


if __name__ == "__main__":
    main()
