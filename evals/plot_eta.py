"""
Plot attack quality against eta, not against total queries.

Every extraction paper reports "accuracy vs number of queries". For a defence
whose whole mechanism is to answer some queries honestly and others not, that
axis hides the only quantity that matters. The paper's own Theorem 2 bounds the
number of *honestly answered sensitive queries* (eta); this plots accuracy and
agreement against exactly that.

If eta determined leakage, every strategy would fall on one curve. If it does
not -- because some honest answers are worth far more than others -- the points
scatter and the theorem is only a weak bound.

Sources:
  logs/sweep_tr.csv   naive attacker across t and r (section 4)
  logs/loophole.csv   cluster / pack / greedy / replay (sections 6-7)

Usage:
    python evals/plot_eta.py
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"naive": "#2471a3", "naive4k": "#2471a3", "cluster": "#e67e22",
          "pack": "#c0392b", "greedy": "#7d3c98", "pbayes": "#d35400",
          "pbayes4k": "#d35400", "replay": "#16a085", "repeat": "#7f8c8d"}

LABELS = {"naive4k": "naive, 4000-query budget",
          "pbayes4k": "pBayes, 4000-query budget",
          "pbayes": "pBayes"}
MARKERS = {"naive": "s", "naive4k": "^", "pbayes": "D", "pbayes4k": "D"}


def load_sweep(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                eta = float(row["attack_eta"])
                acc = float(row["attack_attack_acc"])
                agree = float(row["attack_agreement"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"kind": "naive", "eta": eta, "acc": acc, "agree": agree,
                         "label": f"t{float(row['t']):g}/rf{float(row['r_frac']):g}"})
    return rows


def load_loophole(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not str(row.get("strategy")) in COLORS:
                continue
            try:
                eta = float(row["honest"])
                acc = float(row["attack_acc"])
                agree = float(row["agreement"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"kind": str(row["strategy"]), "eta": eta, "acc": acc,
                         "agree": agree, "label": str(row.get("tag"))})
    return rows


def load_runs(path):
    """Defended single-account points from the 4000-query matrix."""
    def flag(value):
        return 1 if str(value).strip().lower() in ("1", "true", "yes", "t") else 0

    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("defense")) != "queen":
                continue
            if int(float(row.get("clients") or 1)) != 1:
                continue
            if flag(row.get("global_cqs")) != 0:
                continue
            if not flag(row.get("data_aggregate", "True")):
                continue
            if str(row.get("postprocess") or "none") != "none":
                continue
            if str(row.get("aux") or "cifar10test") != "cifar10test":
                continue
            if int(float(row.get("budget") or 0)) != 4000:
                continue
            strategy = str(row.get("strategy"))
            if strategy not in ("naive", "pbayes"):
                continue
            try:
                rows.append({"kind": f"{strategy}4k", "eta": float(row["eta"]),
                             "acc": float(row["attack_acc"]),
                             "agree": float(row["agreement"]),
                             "label": f"{strategy}4k/seed{row.get('seed')}"})
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default=os.path.join("logs", "sweep_tr.csv"))
    parser.add_argument("--loophole", default=os.path.join("logs", "loophole.csv"))
    parser.add_argument("--runs", default=os.path.join("logs", "e1_runs.csv"))
    parser.add_argument("--out", default=os.path.join("logs", "eta.png"))
    parser.add_argument("--undefended", type=float, default=0.7165)
    args = parser.parse_args()

    rows = load_sweep(args.sweep) + load_loophole(args.loophole) + load_runs(args.runs)
    if not rows:
        raise SystemExit("no rows with eta/accuracy found")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    for ax, key, ylabel, title in (
        (axes[0], "acc", "clone accuracy", "accuracy vs honestly answered queries"),
        (axes[1], "agree", "clone/victim agreement",
         "agreement vs honestly answered queries"),
    ):
        for kind, color in COLORS.items():
            pts = [r for r in rows if r["kind"] == kind]
            if not pts:
                continue
            hollow = kind.endswith("4k")
            ax.scatter([r["eta"] for r in pts], [r[key] for r in pts],
                       s=64 if hollow else 70,
                       marker=MARKERS.get(kind, "o"),
                       facecolors="none" if hollow else color,
                       edgecolors=color, linewidths=1.4, label=LABELS.get(kind, kind),
                       zorder=4)
        if key == "acc":
            ax.axhline(args.undefended, ls=":", lw=1, color="#7f8c8d",
                       label=f"undefended ({args.undefended:.3f})")
        ax.set_xlabel("eta  (honestly answered sensitive queries)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    # annotate the honest-attack points: they are the ones that break the curve.
    # All three sit at the right edge with near-identical accuracy, so stagger
    # the labels upward instead of letting them print on top of each other.
    greedy = sorted([r for r in rows if r["kind"] == "greedy"],
                    key=lambda r: r["acc"], reverse=True)
    for k, r in enumerate(greedy):
        axes[0].annotate(str(r["label"]).replace("greedy_rf", "rf"),
                         (r["eta"], r["acc"]), textcoords="offset points",
                         xytext=(-10, 12 - k * 14), ha="right", fontsize=7,
                         color=COLORS["greedy"])

    fig.suptitle("QUEEN: leakage is not a function of eta alone", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")

    print(f"\n{'strategy':<10} {'eta':>6} {'acc':>7} {'agree':>7}  label")
    for r in sorted(rows, key=lambda r: (r["kind"], r["eta"])):
        print(f"{r['kind']:<10} {r['eta']:>6.0f} {r['acc']:>7.4f} {r['agree']:>7.4f}  "
              f"{r['label']}")


if __name__ == "__main__":
    main()
