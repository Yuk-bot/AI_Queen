"""
Where does QUEEN's latency actually go?

Section 1 reports per-query latency by action, but that number is a sum of
three very different costs: one mapping forward (`_measure`), a line search of
victim-head forwards (`_feature_perturb`), and a hand-built projected-gradient
ascent (`_project_cosine`) on top of the shadow-model forwards
(`_gradient_reverse`). A defender choosing where to optimise needs to know which
one dominates, so this separates them.

It also tests the batching assumption directly. QUEEN's state (CQS, overlap
set) is updated per query, and `process_batch` is a loop, so a batch of 32
should cost 32x a batch of 1 -- there is no vectorised path to amortise. That is
a design constraint worth stating rather than discovering at deployment.

Usage:
    python evals/time_perturb.py
    python evals/time_perturb.py --n 128 --repeats 100
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import CFG, ensure_dirs
from defense.queen import load_queen


def timed(fn, repeats, warmup=5):
    for _ in range(warmup):
        fn()
    xs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1000.0)
    xs.sort()
    return {
        "mean_ms": round(statistics.fmean(xs), 4),
        "p50_ms": round(xs[len(xs) // 2], 4),
        "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 4),
        "min_ms": round(xs[0], 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=64,
                        help="images to time each action on")
    parser.add_argument("--repeats", type=int, default=50,
                        help="timed repetitions per microbenchmark")
    parser.add_argument("--out", default=os.path.join(CFG.LOG_DIR, "perturb_cost.json"))
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(CFG.DEVICE)
    torch.manual_seed(CFG.SEED)

    queen = load_queen(t=CFG.QUEEN_T, r=CFG.QUEEN_R, overlap_honest=True, device=device)
    victim = queen.victim

    # In-distribution images with known features; use the test set, never train.
    from attack.knockoff import get_data

    aux, _ = get_data("cifar10test", args.n)
    images = torch.stack([aux[i][0] for i in range(min(args.n, len(aux)))])

    in_region, out_region = [], []
    with torch.no_grad():
        for i in range(len(images)):
            feat = victim.get_feats(images[i].unsqueeze(0).to(device))
            pred = int(victim.feat_to_softmax(feat).argmax(1).item())
            _, d, dbar, _, inside = queen._measure(feat, pred)
            (in_region if inside else out_region).append((i, feat, pred))

    if not in_region:
        raise SystemExit("no in-region images found")

    i, feat, pred = in_region[0]
    x = images[i].unsqueeze(0).to(device)
    with torch.no_grad():
        clean_probs = victim.feat_to_softmax(feat).reshape(-1)
    _, d, dbar, sqs, _ = queen._measure(feat, pred)

    results = {
        "n_in_region": len(in_region),
        "n_out_of_region": len(out_region),
        "line_search_steps": queen.line_search_steps,
        "reverse_iters": queen.reverse_iters,
        "shadow_sample": len(queen.shadows[: queen.shadow_sample]),
        "measure": timed(lambda: queen._measure(feat, pred), args.repeats),
        "feature_perturb": timed(lambda: queen._feature_perturb(feat, pred), args.repeats),
        "gradient_reverse": timed(
            lambda: queen._gradient_reverse(x, clean_probs), args.repeats),
        "victim_forward": timed(
            lambda: victim.feat_to_softmax(victim.get_feats(x)), args.repeats),
        "project_cosine": {},
        "process": {},
        "batch": {},
    }

    # The projection loop on its own, as a function of iteration count: the
    # marginal cost of `reverse_iters` is what a defender would tune.
    target = torch.rand(CFG.NUM_CLASSES, device=device)
    saved = queen.reverse_iters
    for iters in (0, 5, 10, 30, 60):
        queen.reverse_iters = iters
        results["project_cosine"][str(iters)] = timed(
            lambda: queen._project_cosine(target), args.repeats)
    queen.reverse_iters = saved

    # End-to-end process() for each branch. The session is per-branch so the
    # action does not depend on earlier probe state. Warm-up must NOT use the
    # images that are then timed: a first pass puts them within r of themselves,
    # so the second pass takes the overlap path and measures `clean` instead of
    # the branch under test (this silently happened in the first version).
    def process_cost(stream, action, t, prime=0):
        warm = queen.new_session(f"timing-{action}-warm", t=t, r=queen.r, is_benign=True)
        for img in stream:
            queen.process(img, warm)
        session = queen.new_session(f"timing-{action}", t=t, r=queen.r, is_benign=True)
        for img in stream[:prime]:
            queen.process(img, session)
        timed = stream[prime:]
        actions = set()
        t0 = time.perf_counter()
        for img in timed:
            actions.add(queen.process(img, session)["action"])
        per_query = (time.perf_counter() - t0) * 1000.0 / len(timed)
        return round(per_query, 4), sorted(actions)

    n = min(args.n, len(images))
    fresh_in = [images[j] for j, _, _ in in_region[:n]]
    fresh_out = [images[j] for j, _, _ in out_region[:n]]
    # clean: fresh in-region images below t -> the defence returns the normal
    # output (Cond. B). feature_perturb only fires out of region (Cond. A) or
    # on an overlap under --overlap-action perturb, so it must be timed on
    # out-of-region images or the branch is unreachable.
    ms, acts = process_cost(fresh_in, "clean", t=1e9)
    results["process"]["clean"] = {"per_query_ms": ms, "actions": acts,
                                   "note": "fresh in-region images, t=1e9"}
    ms, acts = process_cost(fresh_out, "perturb", t=1e9)
    results["process"]["feature_perturb"] = {"per_query_ms": ms, "actions": acts,
                                             "note": "fresh out-of-region images, t=1e9"}
    ms, acts = process_cost(fresh_in, "reverse", t=0.0)
    results["process"]["gradient_reverse"] = {"per_query_ms": ms, "actions": acts,
                                              "note": "fresh in-region images, t=0"}

    # batch=1 vs batch=32 through the public entry point
    batch = min(32, n)
    imgs = fresh_in[:batch]
    session = queen.new_session("timing-batch", t=1e9, r=queen.r, is_benign=True)
    for img in imgs:
        queen.process(img, session)
    session = queen.new_session("timing-batch2", t=1e9, r=queen.r, is_benign=True)
    t0 = time.perf_counter()
    queen.process_batch(imgs, session)
    batch_per_query = (time.perf_counter() - t0) * 1000.0 / batch

    ms1, _ = process_cost(imgs, "single", t=1e9)
    results["batch"] = {
        "batch_size": batch,
        "serial_per_query_ms": ms1,
        "process_batch_per_query_ms": round(batch_per_query, 4),
        "speedup": round(ms1 / batch_per_query, 3) if batch_per_query > 0 else None,
        "verdict": ("process_batch is a Python loop; batching does not reduce "
                    "per-query cost") if batch_per_query >= 0.9 * ms1 else
                   "process_batch amortises cost",
    }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"victim={CFG.VICTIM_ARCH}  device={device}")
    print(f"in-region {len(in_region)}/{len(images)}  line_search={queen.line_search_steps} "
          f"reverse_iters={queen.reverse_iters} shadows={len(queen.shadows)}")
    print(f"\n{'component':<24} {'mean ms':>9} {'p50':>8} {'p95':>8}")
    for key in ("victim_forward", "measure", "feature_perturb", "gradient_reverse"):
        r = results[key]
        print(f"{key:<24} {r['mean_ms']:>9.3f} {r['p50_ms']:>8.3f} {r['p95_ms']:>8.3f}")
    print(f"\n{'project_cosine iters':<24} {'mean ms':>9}")
    for k, r in results["project_cosine"].items():
        print(f"{k:<24} {r['mean_ms']:>9.4f}")
    print(f"\n{'process() branch':<24} {'per query ms':>13}  actions")
    for key, r in results["process"].items():
        print(f"{key:<24} {r['per_query_ms']:>13.3f}  {r['actions']}")
    b = results["batch"]
    print(f"\nbatch={b['batch_size']}: serial {b['serial_per_query_ms']:.3f} ms/query, "
          f"process_batch {b['process_batch_per_query_ms']:.3f} ms/query, "
          f"speedup {b['speedup']:.2f}x")
    print(f"  {b['verdict']}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
