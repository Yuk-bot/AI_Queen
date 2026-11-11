"""
Can an attacker recover the threshold `t` by probing?

Section 7 of RESULTS.md assumes the attacker knows `t`: `greedy` is handed
`--t 0.2` and spends exactly 0.95 of it. That is a fair worst case, but it is
not how an attacker would start -- the threshold is server-side configuration,
not a published constant.

This script attacks that assumption. The attacker is given the 2-D map (the
same white-box advantage every capacity attack in this repo already assumes)
but *not* `t`, and must infer it from the only signal a black box provides: when
answers stop being clean.

The probe:

  1. pick an in-region image and send it twice to get a baseline answer
     (the second send is an overlap, so it is honest and identical);
  2. send brand-new in-region images that add coverage, keeping >= 1.01r apart
     so each one really does raise CQS;
  3. after every new image, resend the sentinel. While the class is below `t`
     the sentinel is an overlap and the answer is byte-identical to step 1;
     the first time it differs, the class has just crossed `t`;
  4. the attacker's own coverage bookkeeping (same formula as `order_greedy`)
     brackets `t`: it was above the CQS before the crossing and at or below the
     CQS after it.

The sentinel trick is what makes this work. Near-duplicates alone cannot detect
anything -- under Cond. D they are answered honestly forever, so a naive probe
would conclude `t = infinity`. It is the *interleaving* of new coverage with a
repeated sentinel that exposes the flip.

Known limitation, stated rather than hidden: converting the flip point into a
CQS value needs the 2-D map, because CQS is measured in map units. A pure
black-box attacker still learns *how many new queries* it takes to trip the
alarm (column `flip_after_new_queries`), which is enough to stay under the
threshold without ever knowing its numeric value. The bracket is the stronger
result available to an attacker with the map.

Usage:
    python evals/probe_t.py --t 0.2 --r-frac 0.05
    python evals/probe_t.py --t 0.05 --r-frac 0.05 --classes 5
"""

import argparse
import csv
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import CFG, ensure_dirs
from attack.clustered import precompute
from attack.knockoff import get_data, load_victim
from defense.queen import load_queen


def probe_class(queen, images, z, preds, dbar, sqs, in_region, r, cls, idx,
                seed, max_queries, tol=1e-4):
    """
    Run one sentinel probe for class `cls`. Returns a result dict.

    `queen` here is the *server*; the probe only ever looks at the answer it
    returns and at its own bookkeeping of the map.
    """
    g = torch.Generator().manual_seed(seed)
    pool = idx.tolist()
    pool = [pool[j] for j in torch.randperm(len(pool), generator=g).tolist()]
    if len(pool) < 8:
        return None

    session = queen.new_session(f"probe-c{cls}", t=float(queen.t), r=r, is_benign=False)

    sentinel = pool[0]
    resp0 = queen.process(images[sentinel], session)["probs"].detach().cpu()
    cqs = float((r * r) / max(float(dbar[sentinel]), 1e-12) ** 2
                * float(sqs[sentinel]) ** 2)

    anchors = [z[sentinel].reshape(1, -1)]
    new_queries = 0
    for i in pool[1:]:
        if max_queries and new_queries >= max_queries:
            break
        zi = z[i].reshape(1, -1)
        if (torch.cat(anchors) - zi).norm(dim=1).min() < 1.01 * r:
            continue
        if not bool(in_region[i]):
            continue

        queen.process(images[i], session)   # new coverage -> raises CQS
        anchors.append(zi)
        new_queries += 1

        prev = cqs
        cqs += (r * r) / max(float(dbar[i]), 1e-12) ** 2 * float(sqs[i]) ** 2

        # sentinel is an overlap: honest while below t, reversed once flagged
        resp = queen.process(images[sentinel], session)["probs"].detach().cpu()
        if float((resp - resp0).abs().sum()) > tol:
            return {
                "cls": cls,
                "estimate": 0.5 * (prev + cqs),
                "lo": prev,
                "hi": cqs,
                "flip_after_new_queries": new_queries,
                "queries_used": session.n_queries,
                "censored": False,
            }

    return {
        "cls": cls,
        "estimate": None,
        "lo": cqs,
        "hi": None,
        "flip_after_new_queries": None,
        "queries_used": session.n_queries,
        "censored": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t", type=float, default=CFG.QUEEN_T, help="true threshold")
    parser.add_argument("--r", type=float, default=CFG.QUEEN_R)
    parser.add_argument("--r-frac", type=float, default=0.05)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--max-queries", type=int, default=400,
                        help="new-coverage probes per class before giving up")
    parser.add_argument("--aux", default="cifar10test")
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=CFG.SEED)
    parser.add_argument("--out", default=None,
                        help="default: logs/probe_t_t<T>.json, so runs at different t "
                             "do not overwrite each other")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(CFG.DEVICE)
    torch.manual_seed(args.seed)

    victim = load_victim(device)
    aux, _ = get_data(args.aux, args.budget)
    images = torch.stack([aux[i][0] for i in range(len(aux))])

    # The server: the probe is not allowed to read this object's .t, only the
    # answers it returns. (The experiment harness knows it to score the result.)
    queen = load_queen(t=args.t, r=args.r, overlap_honest=True, device=device)
    r = args.r_frac * float(queen.avg_dist_2d.mean())
    queen.r = r

    z, preds, d, dbar, sqs, in_region = precompute(queen, victim, images, device)

    # Probe the classes with the most in-region mass -- the attacker would too.
    counts = torch.bincount(preds[in_region], minlength=CFG.NUM_CLASSES)
    order = torch.argsort(counts, descending=True).tolist()[: args.classes]

    results = []
    for cls in order:
        idx = in_region.nonzero().reshape(-1)[preds[in_region] == cls]
        if idx.numel() < 8:
            continue
        res = probe_class(queen, images, z, preds, dbar, sqs, in_region, r,
                          int(cls), idx, args.seed + int(cls), args.max_queries)
        if res is None:
            continue
        results.append(res)
        est = "censored" if res["estimate"] is None else f"{res['estimate']:.4f}"
        print(f"class {cls:>2}  bracket=({res['lo']:.4f}, "
              f"{'-' if res['hi'] is None else format(res['hi'], '.4f')}]  "
              f"estimate={est}  queries={res['queries_used']}")

    usable = [x for x in results if x["estimate"] is not None]
    summary = {
        "true_t": args.t,
        "r": round(r, 6),
        "r_frac": args.r_frac,
        "classes_probed": len(results),
        "classes_detected": len(usable),
        "queries_used": sum(x["queries_used"] for x in results),
        "estimates": [round(x["estimate"], 4) for x in usable],
        "mean_estimate": round(sum(x["estimate"] for x in usable) / len(usable), 4)
                         if usable else None,
        "abs_error": [round(abs(x["estimate"] - args.t), 4) for x in usable],
        "flip_after_new_queries": [x["flip_after_new_queries"] for x in usable],
        "probes": results,
    }
    out_path = args.out or os.path.join(CFG.LOG_DIR, f"probe_t_t{args.t:g}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    rows_path = os.path.join(CFG.LOG_DIR, "probe_t.csv")
    old_rows = []
    if os.path.exists(rows_path):
        with open(rows_path, newline="", encoding="utf-8") as fh:
            old_rows = [row for row in csv.DictReader(fh)
                        if not (abs(float(row["t"]) - args.t) < 1e-9
                                and abs(float(row["r_frac"]) - args.r_frac) < 1e-9)]
    with open(rows_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["t", "r_frac", "r", "cls", "lo", "hi",
                                           "estimate", "flip_after_new_queries",
                                           "queries_used", "censored"])
        w.writeheader()
        w.writerows(old_rows)
        for x in results:
            w.writerow({"t": args.t, "r_frac": args.r_frac, "r": round(r, 6),
                        "cls": x["cls"], "lo": round(x["lo"], 6),
                        "hi": "" if x["hi"] is None else round(x["hi"], 6),
                        "estimate": "" if x["estimate"] is None else round(x["estimate"], 6),
                        "flip_after_new_queries": x["flip_after_new_queries"] or "",
                        "queries_used": x["queries_used"],
                        "censored": x["censored"]})

    print()
    print(json.dumps({k: v for k, v in summary.items() if k != "probes"}, indent=2))
    if usable:
        print(f"\ntrue t={args.t:.4f}  mean estimate={summary['mean_estimate']:.4f}  "
              f"mean |error|={sum(summary['abs_error']) / len(summary['abs_error']):.4f}")
    print(f"wrote {out_path} and {rows_path}")


if __name__ == "__main__":
    main()
