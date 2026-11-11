"""
Plot the loophole experiment: is honest *and* useful possible?

The x axis is the fraction of queries answered honestly (the loophole), the y
axis is the clone's accuracy (the damage). A defence is doing its job if those
two trade off steeply. A strategy that sits in the top-right corner -- high
honesty AND high clone accuracy -- means Cond. D hands the attacker free,
usable labels.

Reference points come from the paper's default attacker (attack/knockoff.py) so
the new strategies are comparable on the same axes.

Input is logs/loophole.csv from evals/collect_loophole.py.

Usage:
    python evals/plot_loophole.py --undefended 0.7165 --random-honest 0.4375 --random-acc 0.521
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUMERIC = ["honest_frac", "attack_acc", "distinct_queried", "fidelity", "reversed", "budget"]

COLORS = {"pack": "#c0392b", "cluster": "#e67e22", "replay": "#16a085",
          "greedy": "#7d3c98", "repeat": "#7f8c8d"}


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in NUMERIC:
            val = row.get(key)
            try:
                row[key] = float(val) if val not in (None, "") else None
            except (TypeError, ValueError):
                row[key] = None
    return [r for r in rows if r["honest_frac"] is not None and r["attack_acc"] is not None]


def label(row):
    """Tag, with the overlap-action ablation marked so the two packs differ."""
    tag = str(row.get("tag") or row.get("strategy") or "?")
    return tag.replace("_ovperturb", " (perturb)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join("logs", "loophole.csv"))
    parser.add_argument("--out", default=os.path.join("logs", "loophole.png"))
    parser.add_argument("--undefended", type=float, default=None,
                        help="undefended clone accuracy, drawn as the ceiling")
    parser.add_argument("--random-honest", type=float, default=None)
    parser.add_argument("--random-acc", type=float, default=None)
    parser.add_argument("--control-acc", type=float, default=None,
                        help="undefended accuracy at the same *distinct* count as pack; "
                             "the honest way to judge whether free queries were useful")
    parser.add_argument("--control-label", default="no defence, same distinct count")
    args = parser.parse_args()

    rows = load(args.csv)
    if not rows:
        raise SystemExit(f"{args.csv} has no usable rows")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # ---- panel 1: the trade-off
    ax = axes[0]
    if args.undefended is not None:
        ax.axhline(args.undefended, ls=":", lw=1, color="#7f8c8d",
                   label=f"undefended ({args.undefended:.3f})")
    if args.control_acc is not None:
        ax.axhline(args.control_acc, ls="--", lw=1.2, color="#8e44ad",
                   label=f"{args.control_label} ({args.control_acc:.3f})")
    if args.random_honest is not None and args.random_acc is not None:
        ax.scatter([args.random_honest], [args.random_acc], s=120, marker="X",
                   color="#2471a3", zorder=5, label="random queries (knockoff.py)")

    for row in rows:
        name = str(row.get("strategy") or "?")
        ax.scatter([row["honest_frac"]], [row["attack_acc"]], s=95,
                   color=COLORS.get(name, "#555"), zorder=4, label=name)

    # Rows that pile up at honesty = 1.0 cannot carry labels next to their
    # markers (several accuracies differ by <0.01). Put their labels in a
    # right-hand gutter, stacked, with thin leader lines to the marker.
    edge = sorted([r for r in rows if r["honest_frac"] > 0.9],
                  key=lambda r: r["attack_acc"], reverse=True)
    inner = [r for r in rows if r["honest_frac"] <= 0.9]
    gutter_x = 1.04
    for k, row in enumerate(edge):
        note = label(row)
        if row["distinct_queried"]:
            note += f"\n{int(row['distinct_queried'])} img"
        ax.annotate(note, (row["honest_frac"], row["attack_acc"]),
                    xytext=(gutter_x, edge[0]["attack_acc"] - k * 0.055),
                    textcoords="data", fontsize=7, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#999999",
                                    shrinkA=1, shrinkB=5))

    # Interior points get labels above the marker, stacked monotonically from
    # the group's highest accuracy. Using each row's own accuracy as the base
    # made the gap collapse when two rows differed in accuracy by about the
    # stagger step (pack_a60_new vs replay_d800 printed on top of each other).
    inner.sort(key=lambda r: r["honest_frac"])
    group, groups = [], []
    for row in inner:
        if group and row["honest_frac"] - group[-1]["honest_frac"] > 0.15:
            groups.append(group)
            group = []
        group.append(row)
    if group:
        groups.append(group)
    for group in groups:
        y_lab = max(r["attack_acc"] for r in group) + 0.05
        for row in sorted(group, key=lambda r: r["attack_acc"], reverse=True):
            y_lab = max(y_lab, row["attack_acc"] + 0.03)
            note = label(row)
            if row["distinct_queried"]:
                note += f"\n{int(row['distinct_queried'])} img"
            ax.annotate(note, (row["honest_frac"], row["attack_acc"]),
                        xytext=(row["honest_frac"] + 0.012, y_lab),
                        textcoords="data", fontsize=7, va="bottom", ha="left",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="#999999",
                                        shrinkA=1, shrinkB=5))
            y_lab -= 0.075

    ax.set_xlabel("fraction of queries answered honestly (loophole use)")
    ax.set_ylabel("clone accuracy")
    ax.set_title("can the attacker be honest AND accurate?")
    ax.set_xlim(0, 1.32)
    ax.set_ylim(0, 0.85)
    ax.grid(alpha=0.3)

    # one legend entry per strategy, not per run
    handles, labels = ax.get_legend_handles_labels()
    seen, h2, l2 = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            h2.append(h)
            l2.append(l)
    ax.legend(h2, l2, fontsize=8, loc="lower left")

    # ---- panel 2: honesty vs accuracy per run
    ax = axes[1]
    names = [label(r) for r in rows]
    x = range(len(rows))
    width = 0.38
    ax.bar([i - width / 2 for i in x], [r["honest_frac"] for r in rows], width,
           label="honest fraction", color="#2471a3")
    ax.bar([i + width / 2 for i in x], [r["attack_acc"] for r in rows], width,
           label="clone accuracy", color="#c0392b")
    if args.undefended is not None:
        ax.axhline(args.undefended, ls=":", lw=1, color="#7f8c8d", label="undefended")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8, rotation=18, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("what the defence gives away vs what the thief keeps")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    fig.suptitle("QUEEN: exploiting the overlap channel (Cond. D)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
