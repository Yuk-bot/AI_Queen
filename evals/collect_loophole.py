"""
Build the loophole results table from saved artifacts.

Earlier this was a stdout scraper, which was fragile: the background runs pipe
output through Select-String, so the JSON arrives as loose lines, and runs 1 and
4 print an identical `attack: pack ...` header. It also could not tell 'pack'
from 'pack --overlap-action perturb'.

Every run already leaves two unambiguous artifacts, so this reads those instead:

  checkpoints/clone_<tag>.pt   the clone, re-scored on the same held-out split
  logs/attack_<tag>.csv        the audit log, whose `action` column gives
                               clean / feature_perturb / gradient_reverse counts
  logs/attack_<tag>.json       optional sidecar written by attack/clustered.py;
                               used for distinct_queried when present

Re-scoring the checkpoint rather than trusting the printed number also makes the
table reproducible: re-run this script and it recomputes everything.

Usage:
    python evals/collect_loophole.py
    python evals/collect_loophole.py --tags pack_a60 replay_d800 cluster_k64
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from attack.knockoff import evaluate, get_data, load_victim
from config import CFG
from models.resnet import build_model

FIELDS = [
    "tag", "strategy", "budget", "distinct_queried",
    "honest", "honest_frac", "perturbed", "reversed", "max_cqs",
    "attack_acc", "agreement", "victim_acc", "fidelity",
]


def audit_counts(path):
    """Count responses by action. 'clean' is what the paper calls honest output."""
    counts = Counter()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            counts[row["action"]] += 1
    return counts


def discover(tags, ckpt_dir):
    if tags:
        return list(tags)
    found = []
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "clone_*.pt"))):
        tag = os.path.basename(path)[len("clone_"):-len(".pt")]
        # defended runs have an audit log; undefended controls only a sidecar
        has_audit = os.path.exists(os.path.join(CFG.LOG_DIR, f"attack_{tag}.csv"))
        has_sidecar = os.path.exists(os.path.join(CFG.LOG_DIR, f"attack_{tag}.json"))
        if has_audit or has_sidecar:
            found.append(tag)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="*", default=None,
                        help="restrict to these tags (default: every clone with an audit log)")
    parser.add_argument("--out", default=os.path.join(CFG.LOG_DIR, "loophole.csv"))
    parser.add_argument("--budget", type=int, default=8000)
    args = parser.parse_args()

    device = torch.device(CFG.DEVICE)
    victim = load_victim(device)
    _, evalset = get_data("cifar10test", args.budget)
    loader = DataLoader(evalset, batch_size=256, shuffle=False)

    rows = []
    for tag in discover(args.tags, CFG.CKPT_DIR):
        ckpt = os.path.join(CFG.CKPT_DIR, f"clone_{tag}.pt")
        audit = os.path.join(CFG.LOG_DIR, f"attack_{tag}.csv")
        sidecar = os.path.join(CFG.LOG_DIR, f"attack_{tag}.json")

        if not os.path.exists(ckpt):
            print(f"skip {tag}: no checkpoint")
            continue

        counts = Counter()
        n = 0
        if os.path.exists(audit):
            counts = audit_counts(audit)
            n = sum(counts.values())
        else:
            print(f"note {tag}: no audit log for this tag (undefended run or older "
                  f"naming), honesty fields blank")

        honest = counts.get("clean", 0)

        clone = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES)
        clone.load_state_dict(torch.load(ckpt, map_location=device))
        acc, agreement, victim_acc = evaluate(clone.to(device).eval(), victim, evalset, device)

        extra = {}
        if os.path.exists(sidecar):
            with open(sidecar, encoding="utf-8") as fh:
                extra = json.load(fh)

        # The sidecar's honest count must agree with the audit log; if it does
        # not, the tag or the file pairing is wrong, so say so loudly.
        if n and "honest" in extra and int(extra["honest"]) != honest:
            print(f"WARN {tag}: sidecar honest={extra['honest']} but audit log has {honest}")

        rows.append({
            "tag": tag,
            "strategy": tag.split("_")[0],
            "budget": n or extra.get("budget", ""),
            "distinct_queried": extra.get("distinct_queried", ""),
            "honest": honest if n else "",
            "honest_frac": round(honest / n, 4) if n else "",
            "perturbed": counts.get("feature_perturb", 0) if n else "",
            "reversed": counts.get("gradient_reverse", 0) if n else "",
            "max_cqs": extra.get("max_cqs", ""),
            "attack_acc": round(acc, 4),
            "agreement": round(agreement, 4),
            "victim_acc": round(victim_acc, 4),
            "fidelity": round(acc / victim_acc, 4) if victim_acc else "",
        })

    if not rows:
        raise SystemExit("no runs found; run attack/clustered.py first")

    rows.sort(key=lambda r: (str(r["strategy"]), str(r["tag"])))

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {args.out}\n")
    print(f"{'tag':<24} {'q':>6} {'honest':>7} {'dist':>6} {'rev':>6} {'acc':>7} {'fid':>7}")
    print("-" * 70)
    for r in rows:
        print(f"{str(r['tag']):<24} {str(r['budget']):>6} {str(r['honest_frac']):>7} "
              f"{str(r['distinct_queried']):>6} {str(r['reversed']):>6} "
              f"{str(r['attack_acc']):>7} {str(r['fidelity']):>7}")
    print("\nhonest = 'clean' responses; dist = distinct queries (blank if the run "
          "predates the sidecar)")


if __name__ == "__main__":
    main()
