"""
Query-selection attacks against QUEEN.

The paper answers queries that add no new coverage honestly (Cond. D). That is
benign-friendly, but it may be a free channel: if an attacker can keep every
query inside the circle of an earlier one, nothing accumulates, the threshold is
never crossed, and every answer is clean. The open question is whether those
"free" answers are also *useful* -- a 2-D duplicate can still be a visually
different image, because the mapping collapses many dimensions.

This module sweeps three selection strategies against the same defence, budget
and clone recipe, so the only thing that changes is *which* images get queried:

  replay   resend a small pool of images over and over. Maximum honesty, minimum
           information -- the control that shows honest != harmful.
  naive    the ordinary Knockoff baseline: a random permutation of the pool.
  pbayes   posterior-based selection: query the images the victim is least sure
           about first (highest predictive entropy). The "strong recovery"
           baseline from the extraction literature -- if a defence is only
           hiding labels, this is the selector that should defeat it.
  cluster  k-means the auxiliary pool in pixel space and query cluster by
           cluster, so consecutive images are near-duplicates in input space.
           Realistic: needs no knowledge of the defence.
  pack     white-box upper bound. Uses the defence's own 2-D map to place
           "anchors" at least 2r apart and then fills each anchor's r-circle
           with queries. Anchors add coverage, members are free -- and the
           members are *diverse images*, which is exactly the thing that makes
           the channel dangerous.

Identity splitting (`--clients N`): the same budget is spread over N accounts.
With per-account CQS each shard stays under `t`, so the defence never fires;
`--global-cqs` makes the defender pool CQS across accounts instead, which is the
"global aggregation rule" half of that experiment. `--no-data-aggregate` trains
one clone per shard, so the attacker does not pool what it stole.

Reported per strategy: honest fraction (eta / budget), distinct queries, clone
accuracy, fidelity, and how many classes got flagged. The interesting plot is
clone accuracy vs honest fraction: if all strategies sit on one curve, the
loophole is worthless; if `pack` sits above-right, Cond. D is exploitable.

Usage:
    python attack/clustered.py --strategy replay  --distinct 800
    python attack/clustered.py --strategy cluster --clusters 64
    python attack/clustered.py --strategy pack    --anchors 60
    python attack/clustered.py --strategy pack --overlap-action perturb
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from config import CFG, ensure_dirs
from defense.audit import AuditLogger
from defense.queen import load_queen
from evals.analyze_audit import analyze
from attack.knockoff import get_data, load_victim, train_clone, evaluate


# ----------------------------------------------------------------- selection
def precompute(queen, victim, images, device, batch_size=512):
    """2-D projection, predicted class, region flag and SQS for every candidate."""
    feats, preds = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            xb = images[i : i + batch_size].to(device)
            f = victim.get_feats(xb)
            feats.append(f.cpu())
            preds.append(victim.feat_to_softmax(f).argmax(1).cpu())
    feats = torch.cat(feats)
    preds = torch.cat(preds)

    with torch.no_grad():
        z = queen.mapping(feats.to(device)).cpu()
    centers = queen.centers_2d.cpu()[preds]
    dbar = queen.avg_dist_2d.cpu()[preds]
    d = (z - centers).norm(dim=1)
    in_region = d < dbar
    # Eq. 14: SQS = 0.5 * erfc((d - dbar) / dbar), only defined inside the region
    sqs = torch.where(
        in_region,
        0.5 * torch.erfc((d - dbar) / dbar.clamp(min=1e-9)),
        torch.zeros_like(d),
    )
    return z, preds, d, dbar, sqs, in_region


def order_replay(n, distinct, seed, pool=None):
    """Cycle through `distinct` images. pool=None means the whole auxiliary set."""
    g = torch.Generator().manual_seed(seed)
    if pool is None:
        pool = torch.randperm(n, generator=g)
    else:
        pool = pool[torch.randperm(pool.numel(), generator=g)]
    distinct = max(1, min(distinct, pool.numel()))
    return [int(pool[i % distinct]) for i in range(n)]


def order_cluster(images, n, clusters, seed, iters=15):
    """k-means in pixel space, then emit cluster by cluster (tightest first)."""
    g = torch.Generator().manual_seed(seed)
    x = images[:n].reshape(n, -1)
    k = min(clusters, n)
    # k-means++-lite: random init from the pool
    centers = x[torch.randperm(n, generator=g)[:k]].clone()

    for _ in range(iters):
        dist = torch.cdist(x, centers)  # n x k
        assign = dist.argmin(dim=1)
        for c in range(k):
            m = assign == c
            if m.any():
                centers[c] = x[m].mean(dim=0)

    order = []
    for c in range(k):
        idx = (assign == c).nonzero().reshape(-1)
        if idx.numel() == 0:
            continue
        # closest to the centroid first, so the circle fills from the middle out
        idx = idx[dist[idx, c].argsort()]
        order.extend(int(i) for i in idx)
    return order


@torch.no_grad()
def entropy_order(victim, images, device, batch_size=512):
    """
    pBayes-style selection: order candidates by the victim's predictive entropy.

    This is the strongest *label-recovery* selector in the extraction
    literature: it spends budget on the inputs the victim is least certain
    about, which are the ones that pin down its decision boundary. It needs the
    victim's soft outputs for the whole pool, which the attacker has anyway --
    that is what it is stealing.

    The catch for QUEEN is that high-entropy inputs are, almost by definition,
    the ones farthest from their class centre -- i.e. exactly the queries the
    defence perturbs. Whether that hurts the clone is the experiment.
    """
    ent = []
    for i in range(0, len(images), batch_size):
        xb = images[i : i + batch_size].to(device)
        p = victim.feat_to_softmax(victim.get_feats(xb))
        ent.append(-(p * p.clamp_min(1e-12).log()).sum(dim=1).cpu())
    return torch.argsort(torch.cat(ent), descending=True).tolist()


def order_naive(n, budget, seed):
    """Plain Knockoff: a random permutation of the auxiliary pool."""
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=g).tolist()[:budget]


def postprocess(probs, mode):
    """Optional output bottleneck the defender applies to every answer."""
    if mode == "label":
        out = torch.zeros_like(probs)
        out[probs.argmax()] = 1.0
        return out
    if mode == "round1":
        out = torch.round(probs * 10.0) / 10.0
        s = out.sum()
        return out / s if s > 0 else probs
    return probs


def order_greedy(z, preds, dbar, sqs, in_region, r, n, t, seed, margin=0.95):
    """
    White-box capacity maximiser: spend the CQS budget instead of guessing a
    fixed anchor count.

    `pack` stops after `anchors_per_class` anchors, which is arbitrary -- at
    r_frac 0.05 it stopped at max CQS 0.13 against a threshold of 0.2, so it was
    leaving a third of its budget unused. This replicates the defender's own
    bookkeeping (`CQS += (r^2/dbar^2) * sqs^2` for in-region, non-overlapping
    queries, per predicted class) and keeps adding anchors until the next one
    would cross `margin * t`.

    Anchors are >= r apart (just past the overlap test) so each is genuine new
    coverage; using 2r instead leaves an (r, 2r) annulus around every anchor
    that is neither free nor eligible, which wastes most of the pool. Cheap
    anchors are preferred implicitly: the scan skips a candidate whose
    contribution would overshoot the budget but keeps looking, so it drifts
    toward the region boundary where `sqs` (and therefore the cost) is smallest.

    Returns (order, info) where info records the simulated capacity per class.
    """
    g = torch.Generator().manual_seed(seed)
    pool = in_region.nonzero().reshape(-1)
    pool = pool[torch.randperm(pool.numel(), generator=g)]

    by_class = {}
    for i in pool.tolist():
        by_class.setdefault(int(preds[i]), []).append(i)

    budget = margin * t
    min_sep = 1.01 * r          # just outside the overlap radius
    anchors, spent = {}, {}
    for c, idx in by_class.items():
        cqs, chosen = 0.0, []
        for i in idx:
            contrib = (r * r) / max(float(dbar[i]), 1e-12) ** 2 * float(sqs[i]) ** 2
            if cqs + contrib > budget:
                continue                      # too expensive; look for a cheaper one
            if chosen and (z[chosen] - z[i]).norm(dim=1).min() < min_sep:
                continue
            chosen.append(i)
            cqs += contrib
        anchors[c], spent[c] = chosen, cqs

    used = set()
    order = []
    for c in anchors:
        for a in anchors[c]:
            if a in used:
                continue
            used.add(a)
            order.append(a)
            if len(order) >= n:
                return order[:n], {"anchors": len(used), "cqs": spent, "truncated": True}

    # fill each anchor's r-circle with same-class neighbours (free)
    circles = []
    for c, idx in by_class.items():
        idx_t = torch.tensor(idx, dtype=torch.long)
        for a in anchors[c]:
            d = (z[idx_t] - z[a]).norm(dim=1)
            members = [int(i) for i in idx_t[d < r].tolist() if int(i) not in used]
            if members:
                circles.append(members)

    ptr = [0] * len(circles)
    while len(order) < n and any(ptr[k] < len(circles[k]) for k in range(len(circles))):
        for k in range(len(circles)):
            if ptr[k] < len(circles[k]):
                i = circles[k][ptr[k]]
                ptr[k] += 1
                if i not in used:
                    used.add(i)
                    order.append(i)
                    if len(order) >= n:
                        break

    n_anchors, n_distinct = sum(len(v) for v in anchors.values()), len(order)
    if len(order) < n:                      # pad with repeats: always honest, adds nothing
        base = list(order)
        while len(order) < n and base:
            for i in base:
                order.append(i)
                if len(order) >= n:
                    break

    return order[:n], {
        "anchors": n_anchors,
        "members": n_distinct - n_anchors,
        "cqs": spent,
        "truncated": False,
    }


def order_pack(z, preds, in_region, r, n, anchors_per_class, seed, pad="dup"):
    """
    White-box: place anchors >= 2r apart so each is genuine new coverage, then
    fill every anchor's r-circle with queries that therefore count as overlaps.

    Anchors are the only queries that grow CQS; members are free. Both are drawn
    from the in-region pool, so both are answered honestly while below t.

    Two details make the difference between this working and not:

      * Circles are filled with images the victim labels as the *anchor's* class.
        Coverage is tracked per predicted class, so a cross-class member is not
        an overlap at all -- it opens fresh coverage in its own class and pays
        for it. Restricting to one class per circle is what makes members free.
      * Once the free members run out, the remaining budget is filled with
        repeats of already-queried images (pad="dup"). An exact repeat is at
        distance 0, so it is always an overlap and always honest, and it adds no
        coverage. pad="new" instead spills unused pool images, which buys more
        information at the cost of honesty -- that is the ablation, and it is
        what the naive first attempt did by accident.

    The honest-but-redundant trade-off shows up as `distinct_queried`: a dup run
    can reach honest_frac 1.0 while touching far fewer unique images.
    """
    g = torch.Generator().manual_seed(seed)
    pool = in_region.nonzero().reshape(-1)
    pool = pool[torch.randperm(pool.numel(), generator=g)]

    # bucketed by predicted class, in the shuffled order
    by_class = {}
    for i in pool.tolist():
        by_class.setdefault(int(preds[i]), []).append(i)

    anchors = {c: [] for c in by_class}
    for c, idx in by_class.items():
        for i in idx:
            if len(anchors[c]) >= anchors_per_class:
                break
            if anchors[c]:
                stack = z[anchors[c]]
                if (stack - z[i]).norm(dim=1).min() < 2.0 * r:
                    continue
            anchors[c].append(i)

    used = set()
    order = []
    for c in anchors:
        for a in anchors[c]:
            if a in used:
                continue
            used.add(a)
            order.append(a)
            if len(order) >= n:
                return order[:n]

    # second pass: fill each anchor's circle with same-class neighbours,
    # round-robin across anchors so the stream does not exhaust one class first
    circles = []
    for c, idx in by_class.items():
        idx_t = torch.tensor(idx, dtype=torch.long)
        for a in anchors[c]:
            d = (z[idx_t] - z[a]).norm(dim=1)
            members = [int(i) for i in idx_t[d < r].tolist() if int(i) not in used]
            if members:
                circles.append(members)

    ptr = [0] * len(circles)
    while len(order) < n and any(ptr[k] < len(circles[k]) for k in range(len(circles))):
        for k in range(len(circles)):
            if ptr[k] < len(circles[k]):
                i = circles[k][ptr[k]]
                ptr[k] += 1
                if i not in used:
                    used.add(i)
                    order.append(i)
                    if len(order) >= n:
                        break

    if pad == "new":
        for i in pool.tolist():
            if len(order) >= n:
                break
            if i not in used:
                used.add(i)
                order.append(i)

    # pad="dup": repeat what has already been answered, which cannot add coverage
    if len(order) < n:
        base = list(order)
        k = 0
        while len(order) < n and base:
            for i in base:
                order.append(i)
                if len(order) >= n:
                    break

    return order[:n]


# --------------------------------------------------------------------- run
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True,
                        choices=["replay", "naive", "pbayes", "cluster", "pack",
                                 "repeat", "greedy"])
    parser.add_argument("--margin", type=float, default=0.95,
                        help="greedy: fraction of t the simulated CQS may reach")
    parser.add_argument("--clients", type=int, default=1,
                        help="split the budget over N identities, each with its own CQS")
    parser.add_argument("--global-cqs", action="store_true",
                        help="pool CQS across the N identities (defender-side aggregation)")
    parser.add_argument("--no-data-aggregate", action="store_true",
                        help="train one clone per identity instead of pooling the answers")
    parser.add_argument("--postprocess", default="none",
                        choices=["none", "label", "round1"],
                        help="output bottleneck applied to every answer before the clone sees it")
    parser.add_argument("--defense", default="queen", choices=["queen", "none"])
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--aux", default="cifar10test")
    parser.add_argument("--distinct", type=int, default=800, help="replay pool size")
    parser.add_argument("--clusters", type=int, default=64, help="k for cluster")
    parser.add_argument("--anchors", type=int, default=60, help="anchors per class for pack")
    parser.add_argument("--pad", default="dup", choices=["dup", "new"],
                        help="pack: fill leftover budget with repeats (dup, stays honest) "
                             "or unused pool images (new, buys information at a cost in honesty)")
    parser.add_argument("--t", type=float, default=CFG.QUEEN_T)
    parser.add_argument("--r", type=float, default=CFG.QUEEN_R)
    parser.add_argument("--r-frac", type=float, default=None)
    parser.add_argument("--overlap-action", default="honest", choices=["honest", "perturb"])
    parser.add_argument("--seed", type=int, default=CFG.SEED)
    args = parser.parse_args()

    ensure_dirs()
    torch.manual_seed(args.seed)
    device = torch.device(CFG.DEVICE)

    victim = load_victim(device)
    aux, evalset = get_data(args.aux, args.budget)

    queen = session = None
    r = args.r
    # The 2-D map is also the planning oracle: `pack` and `repeat` need it to
    # pick in-region images even when the defence itself is switched off (the
    # undefended control must use the same image pool as the defended run).
    if args.defense == "queen" or args.strategy in ("pack", "repeat", "greedy"):
        queen = load_queen(
            t=args.t, r=args.r, overlap_honest=(args.overlap_action == "honest"), device=device
        )
        if args.r_frac is not None:
            r = args.r_frac * float(queen.avg_dist_2d.mean())
            queen.r = r
        if args.defense == "queen":
            session = queen.new_session("attacker", t=args.t, r=r, is_benign=False)

    print(f"attack: {args.strategy}  defense={args.defense}  budget={args.budget}  "
          f"aux={args.aux}  r={r:g}")

    images = torch.stack([aux[i][0] for i in range(len(aux))])
    n_avail = len(images)

    if queen is not None:
        z, preds, d, dbar, sqs, in_region = precompute(queen, victim, images, device)
        print(f"pool: {n_avail} images, {int(in_region.sum())} in-region "
              f"({float(in_region.float().mean()):.3f})")
    else:
        z = preds = d = dbar = sqs = in_region = None
        print(f"pool: {n_avail} images (no defence state to inspect)")

    if args.strategy in ("pack", "greedy") and in_region is None:
        raise SystemExit(f"--strategy {args.strategy} needs the defence's 2-D map")

    if args.strategy == "replay":
        order = order_replay(n_avail, args.distinct, args.seed)[: args.budget]
        tag = f"replay_d{args.distinct}"
    elif args.strategy == "naive":
        order = order_naive(n_avail, args.budget, args.seed)
        tag = f"naive_b{args.budget}"
    elif args.strategy == "pbayes":
        order = entropy_order(victim, images, device)[: args.budget]
        tag = f"pbayes_b{args.budget}"
    elif args.strategy == "repeat":
        # information-matched control: `distinct` images repeated to the budget,
        # drawn from the in-region pool when there is a defence to ask about.
        # Run it with --defense none to ask "what would this much redundancy
        # have bought without QUEEN at all?"
        pool = in_region.nonzero().reshape(-1) if in_region is not None else None
        order = order_replay(n_avail, args.distinct, args.seed, pool=pool)[: args.budget]
        tag = f"repeat_d{args.distinct}"
    elif args.strategy == "cluster":
        # cluster the whole pool, then take the first `budget` in cluster order,
        # so the stream stays as tightly packed as the budget allows
        order = order_cluster(images, n_avail, args.clusters, args.seed)[: args.budget]
        tag = f"cluster_k{args.clusters}"
    elif args.strategy == "greedy":
        order, info = order_greedy(z, preds, dbar, sqs, in_region, r,
                                   args.budget, args.t, args.seed, margin=args.margin)
        rfrac = args.r_frac if args.r_frac is not None else 0.0
        tag = f"greedy_rf{rfrac:g}"
        print(f"greedy: {info['anchors']} anchors + {info['members']} free members, "
              f"estimated CQS {max(info['cqs'].values()):.4f} (t={args.t})"
              f"{' [truncated by budget]' if info['truncated'] else ''}")
    else:
        order = order_pack(z, preds, in_region, r, args.budget, args.anchors,
                           args.seed, pad=args.pad)
        tag = f"pack_a{args.anchors}_{args.pad}"

    if args.overlap_action != "honest":
        tag += f"_ov{args.overlap_action}"
    if args.postprocess != "none":
        tag += f"_pp{args.postprocess}"
    if args.clients > 1:
        tag += f"_c{args.clients}"
        if args.global_cqs:
            tag += "g"
        if args.no_data_aggregate:
            tag += "n"

    n_distinct = len(set(order))
    print(f"plan: {len(order)} queries, {n_distinct} distinct, "
          f"{len(order) - n_distinct} repeats")

    # ---- identities
    #
    # A real attacker splits work over accounts. With per-account CQS each shard
    # starts from zero, so `--clients 4` turns one 8000-query stream that crosses
    # t into four 2000-query streams that do not. `--global-cqs` is the
    # defender's countermeasure: pool sensitivity across accounts, which makes
    # splitting useless. Both halves are measured here.
    n_shards = max(1, args.clients)
    if session is not None and (n_shards == 1 or args.global_cqs):
        sessions = [session]
        n_shards = args.clients if args.clients > 1 else 1
    elif session is not None:
        sessions = [queen.new_session(f"attacker_c{k}", t=args.t, r=r, is_benign=False)
                    for k in range(n_shards)]
    else:
        sessions = []

    loggers = []
    if sessions:
        for k in range(len(sessions)):
            suffix = f"_c{k}" if len(sessions) > 1 else ""
            loggers.append(AuditLogger(os.path.join(CFG.LOG_DIR, f"attack_{tag}{suffix}.csv")))
            loggers[k].__enter__()

    def session_for(step):
        if not sessions:
            return None
        return sessions[0] if len(sessions) == 1 else sessions[step % len(sessions)]

    # feed the stream
    out_images, out_labels = [], []
    shard_images = [[] for _ in range(n_shards)]
    shard_labels = [[] for _ in range(n_shards)]
    for step, i in enumerate(order):
        img = images[i]
        sess = session_for(step)
        if sess is not None:
            probs = queen.process(img, sess, logger=loggers[step % len(loggers)])["probs"]
            probs = probs.detach().cpu()
        else:
            with torch.no_grad():
                probs = victim.feat_to_softmax(
                    victim.get_feats(img.unsqueeze(0).to(device))
                ).reshape(-1).cpu()
        probs = postprocess(probs, args.postprocess)
        out_images.append(img)
        out_labels.append(probs)
        k = step % n_shards
        shard_images[k].append(img)
        shard_labels[k].append(probs)
        if (step + 1) % 2000 == 0:
            print(f"  queried {step + 1}/{len(order)}")

    for lg in loggers:
        lg.close()

    images_q = torch.stack(out_images)
    labels_q = torch.stack(out_labels)

    shard_accs, shard_agree = [], []
    victim_acc = None
    if args.no_data_aggregate and n_shards > 1:
        # the attacker does not pool what it stole: score each shard's own clone
        for k in range(n_shards):
            if not shard_images[k]:
                continue
            ck = train_clone(torch.stack(shard_images[k]), torch.stack(shard_labels[k]),
                             device, args.epochs)
            a_k, g_k, v_k = evaluate(ck, victim, evalset, device)
            # keep each clone so the run can be audited afterwards
            torch.save(ck.state_dict(),
                       os.path.join(CFG.CKPT_DIR, f"clone_{tag}_c{k}.pt"))
            shard_accs.append(a_k)
            shard_agree.append(g_k)
            del ck
        acc = sum(shard_accs) / len(shard_accs)
        agreement = sum(shard_agree) / len(shard_agree)
        victim_acc = v_k
        clone = None
    else:
        clone = train_clone(images_q, labels_q, device, args.epochs)
        acc, agreement, victim_acc = evaluate(clone, victim, evalset, device)

    summary = {
        "strategy": args.strategy,
        "defense": args.defense,
        "tag": tag,
        "budget": len(order),
        "distinct_queried": len(set(order)),
        "aux": args.aux,
        "epochs": args.epochs,
        "t": args.t,
        "r": r,
        "overlap_action": args.overlap_action,
        "margin": args.margin,
        "clients": args.clients,
        "global_cqs": bool(args.global_cqs),
        "data_aggregate": not args.no_data_aggregate,
        "postprocess": args.postprocess,
        "seed": args.seed,
        "attack_acc": round(acc, 4),
        "agreement": round(agreement, 4),
        "victim_acc": round(victim_acc, 4),
        "fidelity": round(acc / victim_acc, 4) if victim_acc else None,
    }
    if args.no_data_aggregate and shard_accs:
        summary["shard_accs"] = [round(a, 4) for a in shard_accs]
        summary["shard_agreement"] = [round(g, 4) for g in shard_agree]
    if sessions:
        summary.update({
            "honest": int(sum(s.n_honest for s in sessions)),
            "honest_frac": round(sum(s.n_honest for s in sessions) / len(order), 4),
            "perturbed": int(sum(s.n_perturbed for s in sessions)),
            "reversed": int(sum(s.n_reversed for s in sessions)),
            "eta": int(sum(s.n_honest for s in sessions)),
            "max_cqs": round(max(float(s.cqs.max()) for s in sessions), 4),
            "client_max_cqs": [round(float(s.cqs.max()), 4) for s in sessions],
            "client_honest_frac": [round(s.n_honest / max(1, s.n_queries), 4)
                                   for s in sessions],
        })
    print(json.dumps(summary, indent=2))

    out = os.path.join(CFG.CKPT_DIR, f"clone_{tag}.pt")
    if clone is not None:
        torch.save(clone.state_dict(), out)
        print(f"clone saved to {out}")
    else:
        out = os.path.join(CFG.CKPT_DIR, f"clone_{tag}_c0.pt")
        print(f"shard clones saved as clone_{tag}_c*.pt")

    # Sidecar so the result can be rebuilt without scraping stdout. The name
    # carries seed / defence / aux / r because `tag` deliberately does not: a
    # 3-seed matrix, a defended/undefended pair and a CIFAR-100 run all share a
    # tag, and writing them to one file silently keeps only the last one.
    # The legacy `attack_<tag>.json` name is still written for defended
    # in-distribution runs so evals/collect_loophole.py keeps working.
    summary["tag"] = tag
    summary["clone_path"] = out
    stem = (f"attack_{tag}_s{args.seed}_{args.defense}_{args.aux}"
            f"_t{round(args.t, 4):g}_r{round(r, 4):g}")
    if args.overlap_action != "honest":
        stem += f"_ov{args.overlap_action}"
    with open(os.path.join(CFG.LOG_DIR, stem + ".json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    if args.defense == "queen" and args.aux == "cifar10test":
        with open(os.path.join(CFG.LOG_DIR, f"attack_{tag}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
