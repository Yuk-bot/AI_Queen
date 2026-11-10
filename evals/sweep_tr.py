"""
Sweep the two QUEEN hyperparameters against both sides of the trade-off.

The paper fixes t = 0.2 and r = 0.005 and never says how either was chosen, and
never reports what the choice costs benign users. This script produces the curve
they omit: for each (t, r) it measures

    attack_acc   how much the clone still steals
    eta          honestly answered queries (the quantity Theorem 2 bounds)
    benign FPR   share of benign queries that are not answered normally
    benign util  accuracy of the benign user's returned labels
    benign drift mean L1 distance between returned and clean confidence vectors

Design: a cross through the paper's operating point rather than a full grid, so
each knob is isolated.

    r sweep   t = 0.2 fixed, r_frac in {0.01, 0.02, 0.05, 0.10}
    t sweep   r_frac = 0.05 fixed, t in {0.05, 0.10, 0.20, 0.40}

Usage:
    python evals/sweep_tr.py
    python evals/sweep_tr.py --budget 8000 --epochs 25 --out logs/sweep_tr.csv
"""

import argparse
import csv
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import CFG, ensure_dirs
from defense.audit import AuditLogger
from defense.queen import load_queen
from evals.analyze_audit import analyze
from evals.benign_streams import balanced_indices, get_dataset, run_stream

R_SWEEP = [0.01, 0.02, 0.05, 0.10]
T_SWEEP = [0.05, 0.10, 0.20, 0.40]
FIXED_T = 0.20
FIXED_R_FRAC = 0.05


def grid():
    """Cross through the paper's operating point, deduplicated, in a stable order."""
    points = [(FIXED_T, f) for f in R_SWEEP] + [(t, FIXED_R_FRAC) for t in T_SWEEP]
    seen = set()
    out = []
    for t, f in points:
        key = (round(t, 6), round(f, 6))
        if key not in seen:
            seen.add(key)
            out.append((t, f))
    return out


def run_attack(queen, victim, aux, evalset, device, budget, epochs, tag):
    """One Knockoff run. Mirrors attack/knockoff.py so the numbers stay comparable."""
    from attack.knockoff import collect, evaluate, train_clone

    session = queen.new_session(f"attacker-{tag}", t=queen.t, r=queen.r, is_benign=False)
    log_path = os.path.join(CFG.LOG_DIR, f"attack_sweep_{tag}.csv")

    with AuditLogger(log_path) as logger:
        images, soft_labels = collect(aux, budget, victim, device, queen, session, logger)

    clone = train_clone(images, soft_labels, device, epochs)
    acc, agreement, victim_acc = evaluate(clone, victim, evalset, device)

    audit = analyze(log_path)
    del images, soft_labels, clone
    return {
        "attack_acc": round(acc, 4),
        "agreement": round(agreement, 4),
        "victim_acc": round(victim_acc, 4),
        "fidelity": round(acc / victim_acc, 4) if victim_acc > 0 else None,
        "eta": int(session.n_honest),
        "perturbed": int(session.n_perturbed),
        "reversed": int(session.n_reversed),
        "max_cqs": round(float(session.cqs.max()), 4),
        "classes_reversed": audit["classes_reversed"] if audit else None,
        "first_reverse_at": audit["first_reverse_at"] if audit else None,
        "attack_log": os.path.basename(log_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--bench-n", type=int, default=3000, help="benign queries per point")
    parser.add_argument("--out", default=os.path.join(CFG.LOG_DIR, "sweep_tr.csv"))
    parser.add_argument("--seed", type=int, default=CFG.SEED)
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(CFG.DEVICE)

    from attack.knockoff import get_data, load_victim

    victim = load_victim(device)
    aux, evalset = get_data("cifar10test", args.budget)
    benign_ds = get_dataset()
    benign_idx = balanced_indices(
        benign_ds, -(-args.bench_n // CFG.NUM_CLASSES), "interleave", args.seed
    )

    points = grid()
    print(f"victim={CFG.VICTIM_ARCH}  device={device}")
    print(f"attack: budget={args.budget} epochs={args.epochs} aux=cifar10test "
          f"(eval n={len(evalset)})")
    print(f"benign: balanced, n={args.bench_n}")
    print(f"{len(points)} points\n")

    rows = []
    t_start = time.time()
    for i, (t, r_frac) in enumerate(points):
        tag = f"t{t:g}_rf{r_frac:g}"
        print(f"--- [{i+1}/{len(points)}] t={t:g}  r_frac={r_frac:g} " + "-" * 30)

        torch.manual_seed(args.seed + i)
        queen = load_queen(t=t)
        r = r_frac * float(queen.avg_dist_2d.mean())
        queen.r = r

        # benign side
        b = run_stream(
            queen, benign_ds, benign_idx, "balanced", t, r, args.bench_n,
            CFG.LOG_DIR, suffix=f"_sweep_{tag}",
        )
        # attack side
        a = run_attack(queen, victim, aux, evalset, device, args.budget, args.epochs, tag)

        row = {
            "t": t,
            "r_frac": r_frac,
            "r": round(r, 6),
            "benign_fpr": b["false_positive_rate"],
            "benign_utility": b["utility"],
            "benign_utility_clean": b["utility_clean"],
            "benign_drift": b["mean_l1_drift"],
            "benign_max_cqs": b["max_cqs"],
            "benign_first_crossing": b["first_crossing"],
            "benign_p50_ms": b["latency"]["p50"],
            "benign_p99_ms": b["latency"]["p99"],
            **{f"attack_{k}": v for k, v in a.items() if k != "attack_log"},
            "attack_log": a["attack_log"],
        }
        rows.append(row)
        print(f"  benign FPR={row['benign_fpr']:.3f} util={row['benign_utility']:.3f} "
              f"drift={row['benign_drift']:.3f} | attack={row['attack_attack_acc']:.4f} "
              f"eta={row['attack_eta']} rev={row['attack_reversed']}\n")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 78)
    print(f"{'t':>5} {'r_frac':>7} {'r':>8} | {'FPR':>5} {'util':>5} {'drift':>5} "
          f"| {'attack':>7} {'fidel':>6} {'eta':>5} {'rev':>5} {'cls':>4}")
    print("-" * 78)
    for row in rows:
        cls = row.get("attack_classes_reversed")
        print(
            f"{row['t']:>5.2f} {row['r_frac']:>7.2f} {row['r']:>8.4f} | "
            f"{row['benign_fpr']:>5.3f} {row['benign_utility']:>5.3f} {row['benign_drift']:>5.3f} | "
            f"{row['attack_attack_acc']:>7.4f} {row['attack_fidelity'] or 0:>6.4f} "
            f"{row['attack_eta']:>5d} {row['attack_reversed']:>5d} "
            f"{str(cls) if cls is not None else '-':>4}"
        )
    print("=" * 78)
    print(f"wrote {args.out}   ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
