"""
Benign query streams: the E5 experiment.

QUEEN's cumulative sensitivity is a *coverage* measure. That means a legitimate
user who labels a class-balanced dataset looks structurally identical to a
Knockoff attacker. This script measures how often that happens, and what it
costs the benign user in latency and answer quality.

Streams:
  balanced   N images per class (someone labelling an evaluation set)
  random     uniformly random test images
  active     most-uncertain-first (an active-learning user)
  all        run all three

For each stream it reports:
  * false-positive rate   fraction of benign queries that were perturbed/reversed
  * first crossing        query index at which max CQS exceeded t
  * utility               accuracy of the returned argmax against the true label
  * latency p50 / p95 / p99

Usage:
    python evals/benign_streams.py --stream all --n 1000
    python evals/benign_streams.py --stream balanced --order block --n 500
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
import torchvision.transforms as T

from config import CFG, ensure_dirs
from defense.audit import AuditLogger
from defense.queen import load_queen


TEST_TF = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])


def get_dataset():
    return torchvision.datasets.CIFAR10(CFG.DATA_DIR, train=False, download=True, transform=TEST_TF)


def balanced_indices(dataset, per_class, order, seed):
    targets = torch.tensor(dataset.targets)
    g = torch.Generator().manual_seed(seed)
    per_class_idx = {}
    for c in range(CFG.NUM_CLASSES):
        idx = torch.nonzero(targets == c).flatten()
        perm = idx[torch.randperm(len(idx), generator=g)[:per_class]]
        per_class_idx[c] = perm.tolist()

    if order == "block":
        return [i for c in range(CFG.NUM_CLASSES) for i in per_class_idx[c]]

    # interleave: round-robin so every class grows together
    out = []
    for k in range(per_class):
        for c in range(CFG.NUM_CLASSES):
            out.append(per_class_idx[c][k])
    return out


def random_indices(dataset, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(len(dataset), generator=g).tolist()


@torch.no_grad()
def uncertainty_indices(queen, dataset, batch_size=256):
    """Most-uncertain-first, i.e. what an active-learning user would send."""
    scores = torch.empty(len(dataset))
    for start in range(0, len(dataset), batch_size):
        stop = min(start + batch_size, len(dataset))
        imgs = torch.stack([dataset[i][0] for i in range(start, stop)])
        probs = queen.victim.feat_to_softmax(queen.victim.get_feats(imgs))
        scores[start:stop] = 1.0 - probs.max(dim=1).values
    return torch.argsort(scores, descending=True).tolist()


def summarize(latencies):
    t = torch.tensor(latencies, dtype=torch.float64)
    return {
        "mean": float(t.mean()),
        "p50": float(t.quantile(0.50)),
        "p95": float(t.quantile(0.95)),
        "p99": float(t.quantile(0.99)),
        "max": float(t.max()),
    }


def run_stream(queen, dataset, indices, name, t, r, n, log_dir, suffix="", batch=1):
    session = queen.new_session(f"benign-{name}", t=t, r=r, is_benign=True)
    path = os.path.join(log_dir, f"benign_{name}_t{t:g}_r{r:g}{suffix}.csv")

    actions = Counter()
    latencies = []
    group_ms = []          # per-query wait time when queries arrive in batches
    group_start = None
    correct = 0
    clean_correct = 0
    drift = 0.0
    first_cross = None
    class_cross = {}

    stream = indices[:n]
    prefetched = []
    with AuditLogger(path) as logger:
        for i, idx in enumerate(stream):
            if batch > 1:
                if i % batch == 0:
                    # Fetch the whole group before starting the clock. The serial
                    # path times queen.process() only, so dataset I/O must not
                    # be inside the batch window either.
                    prefetched = [dataset[j] for j in stream[i:i + batch]]
                    group_start = time.perf_counter()
                img, label = prefetched[i % batch]
            else:
                img, label = dataset[idx]
            result = queen.process(img, session, logger=logger)

            actions[result["action"]] += 1
            latencies.append(result["latency_ms"])
            correct += int(result["out_pred"] == int(label))
            clean_correct += int(result["pred"] == int(label))
            drift += float((result["probs"] - result["clean_probs"]).abs().sum())

            if batch > 1 and (i % batch == batch - 1 or i == len(stream) - 1):
                done = i % batch + 1
                group_ms.append((time.perf_counter() - group_start) * 1000.0 / done)

            if first_cross is None and float(session.cqs.max()) > t:
                first_cross = i
            for c in range(CFG.NUM_CLASSES):
                if c not in class_cross and float(session.cqs[c]) > t:
                    class_cross[c] = i

    total = sum(actions.values())
    honest = actions["clean"]
    latency = {k: round(v, 2) for k, v in summarize(latencies).items()}
    if batch > 1 and group_ms:
        latency["batch_per_query"] = {k: round(v, 2) for k, v in summarize(group_ms).items()}
    summary = {
        "stream": name,
        "n": total,
        "t": t,
        "r": r,
        "batch": batch,
        "false_positive_rate": round(1.0 - honest / max(total, 1), 4),
        "honest": honest,
        "feature_perturb": actions["feature_perturb"],
        "gradient_reverse": actions["gradient_reverse"],
        "utility": round(correct / max(total, 1), 4),
        "utility_clean": round(clean_correct / max(total, 1), 4),
        "mean_l1_drift": round(drift / max(total, 1), 4),
        "first_crossing": first_cross,
        "classes_crossed": len(class_cross),
        "max_cqs": round(float(session.cqs.max()), 4),
        "latency": latency,
        "log": path,
    }
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", default="all", choices=["balanced", "random", "active", "all"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument(
        "--per-class", type=int, default=None,
        help="images per class for the balanced stream (default: derived from --n)",
    )
    parser.add_argument("--order", default="interleave", choices=["interleave", "block"])
    parser.add_argument("--t", type=float, default=CFG.QUEEN_T)
    parser.add_argument("--r", type=float, default=CFG.QUEEN_R)
    parser.add_argument(
        "--r-frac", type=float, default=None,
        help="set r = r_frac * mean(avg_dist_2d); r is scale-dependent, "
             "so absolute values do not transfer between feature maps",
    )
    parser.add_argument(
        "--overlap-action", default="honest", choices=["honest", "perturb"],
        help="response to a query that adds no new coverage (default: honest)",
    )
    parser.add_argument("--seed", type=int, default=CFG.SEED)
    parser.add_argument("--batch", type=int, default=1,
                        help="queries are submitted in groups of this size; reports the "
                             "per-query wait time within a batch (QUEEN is stateful per "
                             "query, so batching does not change the per-query latency)")
    parser.add_argument("--tag", default="",
                        help="extra filename suffix, so a new run does not overwrite an "
                             "existing artifact with the same t and r")
    args = parser.parse_args()

    ensure_dirs()
    queen = load_queen(
        t=args.t, r=args.r, overlap_honest=(args.overlap_action == "honest")
    )
    dataset = get_dataset()

    if args.r_frac is not None:
        scale = float(queen.avg_dist_2d.mean())
        r = args.r_frac * scale
        print(f"r = {args.r_frac:g} * mean(avg_dist) = {args.r_frac:g} * {scale:.4f} = {r:.5f}")
    else:
        r = args.r

    print(f"victim={CFG.VICTIM_ARCH}  t={args.t:g}  r={r:g}  n={args.n}")
    print(f"shadows={len(queen.shadows)}\n")

    per_class = args.per_class
    if per_class is None:
        per_class = -(-args.n // CFG.NUM_CLASSES)  # ceil, so the pool covers --n

    wanted = ["balanced", "random", "active"] if args.stream == "all" else [args.stream]
    results = []
    for name in wanted:
        if name == "balanced":
            idx = balanced_indices(dataset, per_class, args.order, args.seed)
        elif name == "random":
            idx = random_indices(dataset, args.seed)
        else:
            idx = uncertainty_indices(queen, dataset)

        results.append(run_stream(
            queen, dataset, idx, name, args.t, r, args.n, CFG.LOG_DIR,
            suffix=("" if args.overlap_action == "honest"
                    else f"_ov{args.overlap_action}") + args.tag,
            batch=args.batch,
        ))
        print(f"{name:<9} " + str(results[-1]))

    print("\nsummary")
    print(f"{'stream':<9} {'FPR':>6} {'honest':>7} {'perturb':>8} {'reverse':>8} "
          f"{'util':>6} {'util0':>6} {'drift':>6} {'first':>6} "
          f"{'p50ms':>7} {'p95ms':>7} {'p99ms':>7}")
    for r_ in results:
        print(
            f"{r_['stream']:<9} {r_['false_positive_rate']:>6.3f} {r_['honest']:>7d} "
            f"{r_['feature_perturb']:>8d} {r_['gradient_reverse']:>8d} {r_['utility']:>6.3f} "
            f"{r_['utility_clean']:>6.3f} {r_['mean_l1_drift']:>6.3f} "
            f"{str(r_['first_crossing']):>6} {r_['latency']['p50']:>7.1f} "
            f"{r_['latency']['p95']:>7.1f} {r_['latency']['p99']:>7.1f}"
        )
        if args.batch > 1 and "batch_per_query" in r_["latency"]:
            b = r_["latency"]["batch_per_query"]
            print(f"          batch={args.batch}: per-query wait "
                  f"p50={b['p50']:.1f} p95={b['p95']:.1f} p99={b['p99']:.1f} ms")


if __name__ == "__main__":
    main()
