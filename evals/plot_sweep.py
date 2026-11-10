"""
Plot the t / r sweep produced by evals/sweep_tr.py.

Produces one figure with two panels (one knob each) plus a Pareto scatter of the
actual trade-off: attack accuracy on the y-axis, benign false-positive rate on
the x-axis. The Pareto view is the point of the exercise — it shows the frontier
the paper never draws.

Usage:
    python evals/plot_sweep.py
    python evals/plot_sweep.py --csv logs/sweep_tr.csv --out logs/sweep_tr.png
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in (
            "t", "r_frac", "r", "benign_fpr", "benign_utility", "benign_drift",
            "attack_attack_acc", "attack_fidelity", "attack_eta", "attack_reversed",
        ):
            if key in row and row[key] not in ("", "None"):
                row[key] = float(row[key])
    return rows


def fixed(rows, key, value, tol=1e-6):
    return sorted(
        [r for r in rows if abs(r[key] - value) < tol], key=lambda r: r["r_frac" if key == "t" else "t"]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join("logs", "sweep_tr.csv"))
    parser.add_argument("--out", default=os.path.join("logs", "sweep_tr.png"))
    parser.add_argument("--fixed-t", type=float, default=0.20)
    parser.add_argument("--fixed-r-frac", type=float, default=0.05)
    parser.add_argument("--baseline", type=float, default=None,
                        help="undefended attack accuracy to draw as a reference line")
    args = parser.parse_args()

    rows = load(args.csv)
    if not rows:
        raise SystemExit(f"{args.csv} is empty")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # ---- panel 1: sweep r_frac, t fixed
    ax = axes[0]
    sel = fixed(rows, "t", args.fixed_t)
    if sel:
        xs = [r["r_frac"] for r in sel]
        ax.plot(xs, [r["attack_attack_acc"] for r in sel], "o-", color="#c0392b", label="attack acc")
        ax.plot(xs, [r["benign_fpr"] for r in sel], "s--", color="#2471a3", label="benign FPR")
        ax.plot(xs, [r["benign_utility"] for r in sel], "^:", color="#148f77", label="benign utility")
        ax.set_xscale("log")
    ax.set_xlabel("r_frac  (r = r_frac · mean avg_dist)")
    ax.set_title(f"r sweep  (t = {args.fixed_t:g} fixed)")
    if args.baseline is not None:
        ax.axhline(args.baseline, ls=":", lw=1, color="#7f8c8d", label="undefended")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # ---- panel 2: sweep t, r_frac fixed
    ax = axes[1]
    sel = fixed(rows, "r_frac", args.fixed_r_frac)
    if sel:
        xs = [r["t"] for r in sel]
        ax.plot(xs, [r["attack_attack_acc"] for r in sel], "o-", color="#c0392b", label="attack acc")
        ax.plot(xs, [r["benign_fpr"] for r in sel], "s--", color="#2471a3", label="benign FPR")
        ax.plot(xs, [r["benign_utility"] for r in sel], "^:", color="#148f77", label="benign utility")
        ax.set_xscale("log")
    ax.set_xlabel("t  (CQS threshold)")
    ax.set_title(f"t sweep  (r_frac = {args.fixed_r_frac:g} fixed)")
    # log scale + default ticks collide at 0.3/0.4, so pin ticks to the sampled values
    ax.set_xticks([r["t"] for r in sel] if sel else [])
    ax.set_xticklabels([f"{r['t']:g}" for r in sel] if sel else [])
    ax.minorticks_off()
    if args.baseline is not None:
        ax.axhline(args.baseline, ls=":", lw=1, color="#7f8c8d", label="undefended")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # ---- panel 3: Pareto, attack acc vs benign FPR
    #
    # Split by regime, because it is the most important thing in the sweep: if a
    # point never crossed t, gradient reversal never fired and the defence is
    # *only* feature perturbation. Those points cluster together and are not
    # independent samples of the trade-off, so they get one label and their own
    # marker instead of individual annotations that overprint.
    ax = axes[2]
    xs = [r["benign_fpr"] for r in rows]
    ys = [r["attack_attack_acc"] for r in rows]
    crossed = [i for i, r in enumerate(rows) if r["attack_reversed"] > 0]
    never = [i for i, r in enumerate(rows) if r["attack_reversed"] == 0]

    if args.baseline is not None:
        ax.scatter([0.0], [args.baseline], s=110, marker="*", color="#34495e",
                   zorder=4, label=f"undefended ({args.baseline:.3f})")
    if never:
        ax.scatter([xs[i] for i in never], [ys[i] for i in never], s=55, marker="s",
                   color="#95a5a6", zorder=3,
                   label="perturbation only (never crossed t)")
        cx = sum(xs[i] for i in never) / len(never)
        cy = sum(ys[i] for i in never) / len(never)
        ax.annotate(
            "r=0.01, 0.02; t=0.4\nfloor ≈ 0.65",
            (cx, cy), textcoords="offset points", xytext=(12, 12),
            fontsize=7, color="#566573",
        )
    if crossed:
        ax.scatter([xs[i] for i in crossed], [ys[i] for i in crossed], s=60,
                   color="#c0392b", zorder=3, label="reversal active")
        for k, i in enumerate(sorted(crossed)):  # stagger so adjacent labels clear
            ax.annotate(
                f"t={rows[i]['t']:g}\nr={rows[i]['r_frac']:g}",
                (xs[i], ys[i]), textcoords="offset points",
                xytext=(10, 6) if k % 2 == 0 else (10, -18), fontsize=7,
            )

    ordered = sorted(zip(xs, ys))
    frontier, best = [], float("inf")
    for x, y in ordered:
        if y < best:
            best = y
            frontier.append((x, y))
    if frontier:
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], "--",
                color="#7f8c8d", label="Pareto frontier", zorder=2)
    ax.set_xlabel("benign false-positive rate")
    ax.set_ylabel("attack accuracy")
    ax.set_title("trade-off: lower-left is better")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("QUEEN: attack resistance vs benign cost", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
