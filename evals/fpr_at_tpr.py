"""
Benign false-positive rate at a fixed attacker detection rate.

The paper reports a "recorded ratio" with no reference point, so a defender
cannot tell whether 40% of benign queries being altered is a lot or a little.
The standard way to make that comparable is a detection trade-off: fix how many
of the attacker's queries the defence catches (TPR), then ask what it costs
benign users at that same operating point (FPR).

For the attacker, "detected" means the answer was not clean. For a benign user
the same event is a false positive by definition. Both come from the same
(t, r) points in logs/sweep_tr.csv, so the comparison is apples to apples.

Interpolation is linear between measured points; with a handful of (t, r)
points this is a summary, not a precise ROC.

Usage:
    python evals/fpr_at_tpr.py --budget 8000
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path, budget):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                detected = (float(row["attack_perturbed"])
                            + float(row["attack_reversed"]))
                rows.append({
                    "t": float(row["t"]),
                    "r_frac": float(row["r_frac"]),
                    "tpr": detected / budget,
                    "fpr": float(row["benign_fpr"]),
                    "acc": float(row["attack_attack_acc"]),
                    "eta": float(row["attack_eta"]),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(rows, key=lambda r: r["tpr"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default=os.path.join("logs", "sweep_tr.csv"))
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--targets", default="0.5,0.75,0.9")
    parser.add_argument("--out", default=os.path.join("logs", "fpr_at_tpr.png"))
    args = parser.parse_args()

    rows = load(args.sweep, args.budget)
    if len(rows) < 2:
        raise SystemExit(f"need at least two points in {args.sweep}")

    xs = np.array([r["tpr"] for r in rows])
    fpr = np.array([r["fpr"] for r in rows])
    acc = np.array([r["acc"] for r in rows])
    targets = [float(x) for x in args.targets.split(",")]

    print(f"{'TPR (attacker caught)':>22} {'benign FPR':>11} {'clone acc':>10}")
    table = []
    for target in targets:
        if target < xs.min() - 1e-9 or target > xs.max() + 1e-9:
            print(f"{target:>22.2f} {'out of range':>11} {'':>10}")
            continue
        f = float(np.interp(target, xs, fpr))
        a = float(np.interp(target, xs, acc))
        table.append((target, f, a))
        print(f"{target:>22.2f} {f:>11.3f} {a:>10.4f}")

    out_csv = os.path.splitext(args.out)[0] + ".csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tpr", "benign_fpr", "attack_acc"])
        for row in table:
            w.writerow([row[0], round(row[1], 4), round(row[2], 4)])

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(xs, fpr, "o-", color="#c0392b", lw=2, label="benign false-positive rate")

    # Points that share an operating point (the inert low-r rows and every
    # t that this pool cannot reach) would otherwise stack their labels into an
    # unreadable blob -- and a naive merge would also mislabel them, since
    # t=0.2 (r<=0.02), t=0.4 and t=0.5 land on the same pixel.
    merged = {}
    for r in rows:
        merged.setdefault((round(r["tpr"], 4), round(r["fpr"], 4)), []).append(r)

    def describe(group):
        parts = []
        for t in sorted({g["t"] for g in group}):
            rfs = sorted({g["r_frac"] for g in group if g["t"] == t})
            if len(rfs) >= 3 and set(rfs) <= {0.001, 0.005, 0.01, 0.02}:
                parts.append(f"t{t:g} (rf<=0.02)")
            else:
                parts.extend(f"t{t:g}/rf{rf:g}" for rf in rfs)
        return ", ".join(parts)

    for (tpr, fp), group in merged.items():
        text = describe(group)
        if len(describe(group).split(",")) > 1:
            ax.annotate(text, (tpr, fp), textcoords="offset points",
                        xytext=(0, -46), ha="center", fontsize=6.5,
                        color="#7f8c8d",
                        arrowprops=dict(arrowstyle="-", color="#bdc3c7", lw=0.8))
        else:
            right_edge = tpr > 0.9
            ax.annotate(text, (tpr, fp), textcoords="offset points",
                        xytext=(-8, -12) if right_edge else (6, -12),
                        ha="right" if right_edge else "left",
                        fontsize=7, color="#7f8c8d")
    ax.scatter([x[0] for x in table], [x[1] for x in table], s=110, marker="X",
               color="#2471a3", zorder=5, label="interpolated target")
    ax.set_xlabel("attacker detection rate (TPR = share of attack queries not answered clean)")
    ax.set_ylabel("benign false-positive rate at the same setting")
    ax.set_title("the same knob, priced on both sides")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    ax2 = ax.twinx()
    ax2.plot(xs, acc, "s--", color="#7d3c98", lw=1.5, ms=5,
             label="clone accuracy")
    ax2.set_ylabel("clone accuracy", color="#7d3c98")
    ax2.tick_params(axis="y", colors="#7d3c98")
    ax2.set_ylim(0, 0.85)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out} and {out_csv}")


if __name__ == "__main__":
    main()
