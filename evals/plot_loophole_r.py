"""
Does any `r` close the loophole without ruining benign users?

Section 6 measured the honest attacker at one `r`. That is not enough to
recommend anything, because `r` pulls two ways at once: it sets the CQS gain per
new query (smaller `r` -> the threshold is harder to reach) and it sets how much
of the 2-D plane one anchor's circle covers (smaller `r` -> more anchors fit, so
more distinct images can be harvested honestly).

Three panels:

  A  clone accuracy vs r: the greedy (100% honest) attacker, the naive attacker,
     and the undefended ceiling. `r` collapses the naive attacker and barely
     touches the honest one.
  B  what the same knob costs benign users (FPR up, utility down).
  C  clone accuracy vs the number of *distinct* images harvested, with the
     undefended runs on the same distinct counts as a control. If the greedy
     points sit on the undefended curve, the defence changed nothing except how
     many unique images an honest attacker can afford.

Attacker rows come from logs/loophole.csv (strategy greedy / repeat); benign
cost from logs/sweep_tr.csv at the matching threshold (section 4).

Usage:
    python evals/plot_loophole_r.py --undefended 0.7165
"""

import argparse
import csv
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG_RE = re.compile(r"rf(?P<rf>[0-9.]+)")


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in ("attack_acc", "distinct_queried", "honest_frac", "max_cqs", "reversed"):
            try:
                row[key] = float(row[key])
            except (KeyError, TypeError, ValueError):
                row[key] = None
        row["r_frac"] = None
        m = TAG_RE.search(str(row.get("tag", "")))
        if m:
            row["r_frac"] = float(m.group("rf"))
    return rows


def load_benign(path, t):
    """
    Benign FPR/utility at threshold `t`, keyed by r_frac.

    The sweep file holds several rows per r_frac (it varies t too), and keying on
    r_frac alone silently picked up the last one -- at r_frac 0.05 that is the
    t=0.4 row, reporting FPR 0.393 instead of the t=0.2 value 0.408.
    """
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["t"]) - t) > 1e-9:
                continue
            out[round(float(row["r_frac"]), 3)] = {
                "fpr": float(row["benign_fpr"]),
                "util": float(row["benign_utility"]),
                "naive_acc": float(row["attack_attack_acc"]),
            }
    return out


def log_x(ax, xs):
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.minorticks_off()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loophole", default=os.path.join("logs", "loophole.csv"))
    parser.add_argument("--sweep", default=os.path.join("logs", "sweep_tr.csv"))
    parser.add_argument("--out", default=os.path.join("logs", "loophole_r.png"))
    parser.add_argument("--undefended", type=float, default=0.7165)
    parser.add_argument("--t", type=float, default=0.2,
                        help="threshold the greedy runs used; selects matching sweep rows")
    args = parser.parse_args()

    rows = load_rows(args.loophole)
    att = sorted([r for r in rows if r["strategy"] == "greedy" and r["r_frac"] is not None],
                 key=lambda r: r["r_frac"])
    ctl = [r for r in rows if r["strategy"] == "repeat" and r["distinct_queried"]]
    ben = load_benign(args.sweep, args.t)

    if not att:
        raise SystemExit(f"no greedy_rf* rows in {args.loophole}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))

    # ---------------------------------------------------------------- panel A
    ax = axes[0]
    xs = [r["r_frac"] for r in att]
    ax.plot(xs, [r["attack_acc"] for r in att], "o-", color="#c0392b", lw=2,
            label="greedy attacker (100% honest)")
    # distinct count rides along with each label instead of a second y-axis:
    # a twinx here printed its label into panel B's margin and squeezed both
    for r in att:
        ax.annotate(f"{r['attack_acc']:.3f}\n{r['distinct_queried']:.0f} img",
                    (r["r_frac"], r["attack_acc"]),
                    textcoords="offset points", xytext=(0, -30),
                    ha="center", fontsize=7, color="#c0392b", linespacing=1.2)
    if ben:
        bx = sorted(ben)
        ax.plot(bx, [ben[x]["naive_acc"] for x in bx], "s--", color="#2471a3",
                lw=1.5, ms=5, label="naive attacker (random queries)")
    ax.axhline(args.undefended, ls=":", lw=1, color="#7f8c8d",
               label=f"undefended ({args.undefended:.3f})")
    ax.set_xlabel("r_frac  (r = r_frac x mean dbar)")
    ax.set_ylabel("clone accuracy")
    ax.set_title("A. r only hurts the attacker who ignores Cond. D")
    log_x(ax, xs)
    ax.set_ylim(0, 0.85)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower left")

    # ---------------------------------------------------------------- panel B
    ax = axes[1]
    if ben:
        bx = sorted(ben)
        ax.plot(bx, [ben[x]["fpr"] for x in bx], "o-", color="#c0392b", lw=2,
                label="benign false-positive rate (lower is better)")
        ax.plot(bx, [ben[x]["util"] for x in bx], "s-", color="#16a085", lw=2,
                label="benign utility (higher is better)")
        for x in bx:
            ax.annotate(f"{ben[x]['fpr']:.2f}", (x, ben[x]["fpr"]),
                        textcoords="offset points", xytext=(0, -15),
                        ha="center", fontsize=7, color="#c0392b")
    ax.set_xlabel("r_frac")
    ax.set_ylabel("fraction")
    ax.set_title("B. what the same knob costs benign users")
    log_x(ax, sorted(ben) or [0.02, 0.05, 0.1])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower left")

    # ---------------------------------------------------------------- panel C
    ax = axes[2]
    ctl_x = [r["distinct_queried"] for r in ctl] + [8000.0]
    ctl_y = [r["attack_acc"] for r in ctl] + [args.undefended]
    order = sorted(zip(ctl_x, ctl_y))
    ax.plot([p[0] for p in order], [p[1] for p in order], "s--", color="#7f8c8d",
            lw=1.5, label="undefended (same distinct count)")
    # annotations are staggered: at r_frac 0.05 and 0.02 the points sit ~10 px
    # apart, so identical offsets printed the two labels on top of each other
    stagger = {(10, 12), (10, -20), (-10, 12)}
    for k, r in enumerate(sorted(att, key=lambda r: r["distinct_queried"])):
        ax.scatter([r["distinct_queried"]], [r["attack_acc"]], s=90,
                   color="#c0392b", zorder=4)
        dx, dy = sorted(stagger)[k % len(stagger)]
        ax.annotate(f"r_frac {r['r_frac']:g}", (r["distinct_queried"], r["attack_acc"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8,
                    ha="left" if dx > 0 else "right", color="#c0392b")
    ax.scatter([], [], s=90, color="#c0392b", label="QUEEN, 100% honest")
    ax.set_xlabel("distinct images harvested")
    ax.set_ylabel("clone accuracy")
    ax.set_title("C. accuracy tracks distinct images, not the defence")
    ax.set_xlim(0, 8500)
    ax.set_ylim(0, 0.85)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("QUEEN: the overlap loophole vs the r knob", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")

    print(f"\n{'r_frac':>7} {'honest':>7} {'distinct':>9} {'rev':>5} {'cqs':>7} "
          f"{'acc':>7} {'benign FPR':>11} {'benign util':>11} {'naive':>7}")
    for r in att:
        b = ben.get(round(r["r_frac"], 3), {})
        print(f"{r['r_frac']:>7g} {r['honest_frac']:>7.3f} {r['distinct_queried']:>9.0f} "
              f"{r['reversed'] or 0:>5.0f} {r['max_cqs'] or 0:>7.4f} {r['attack_acc']:>7.4f} "
              f"{b.get('fpr', float('nan')):>11.3f} {b.get('util', float('nan')):>11.3f} "
              f"{b.get('naive_acc', float('nan')):>7.4f}")

    if ctl:
        print(f"\nundefended controls (distinct -> accuracy): "
              + ", ".join(f"{r['distinct_queried']:.0f}->{r['attack_acc']:.4f}" for r in ctl)
              + f", 8000->{args.undefended:.4f}")


if __name__ == "__main__":
    main()
