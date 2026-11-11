"""
Per-class breakdown of what the clone actually stole.

The aggregate number (0.7165 undefended -> 0.5210 defended) hides the fact that
QUEEN only flagged 7 of 10 classes in 8000 queries. For the other 3, gradient
reverse never fired, so the clone had an unimpeded view of them. This script
asks the obvious follow-up: is the surviving clone accuracy concentrated in
exactly the classes that were never flagged?

That matters because a defence that protects 7 classes uniformly and loses 3
outright is a different claim from one that degrades all 10 a little. Averages
cannot tell them apart; this can.

Evaluation reuses the exact split from attack/knockoff.py: the last 2000 CIFAR-10
test images, disjoint from both the victim's training set and the 8000 query
images. No retraining -- it loads the saved clones.

Usage:
    python evals/per_class.py
    python evals/per_class.py --clones checkpoints/clone_none_b8000.pt \
        checkpoints/clone_queen_b8000.pt --audit logs/attack_queen_b8000_t0.2_r0.068485.csv
"""

import argparse
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from attack.knockoff import get_data, load_victim
from config import CFG
from models.resnet import build_model


def load_clone(path, device):
    clone = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES)
    clone.load_state_dict(torch.load(path, map_location=device))
    return clone.to(device).eval()


@torch.no_grad()
def score(clone, victim, loader, device):
    """Per-class (n, victim accuracy, clone accuracy, clone/victim agreement)."""
    n = torch.zeros(CFG.NUM_CLASSES)
    v_ok = torch.zeros(CFG.NUM_CLASSES)
    c_ok = torch.zeros(CFG.NUM_CLASSES)
    agree = torch.zeros(CFG.NUM_CLASSES)

    for x, y in loader:
        x = x.to(device)
        vp = victim(x).argmax(1).cpu()
        cp = clone(x).argmax(1).cpu()
        for c in range(CFG.NUM_CLASSES):
            m = y == c
            k = int(m.sum())
            if not k:
                continue
            n[c] += k
            v_ok[c] += int((vp[m] == c).sum())
            c_ok[c] += int((cp[m] == c).sum())
            agree[c] += int((cp[m] == vp[m]).sum())

    return n, v_ok / n.clamp(min=1), c_ok / n.clamp(min=1), agree / n.clamp(min=1)


def reversed_per_class(path):
    """Count gradient_reverse responses per predicted class from an audit log."""
    if not os.path.exists(path):
        return None
    counts = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["action"] == "gradient_reverse":
                c = int(row["pred"])
                counts[c] = counts.get(c, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clones",
        nargs="+",
        default=[
            os.path.join(CFG.CKPT_DIR, "clone_none_b8000.pt"),
            os.path.join(CFG.CKPT_DIR, "clone_queen_b8000.pt"),
            os.path.join(CFG.CKPT_DIR, "clone_queen_b8000_ovperturb.pt"),
        ],
    )
    parser.add_argument(
        "--audit",
        default=os.path.join(CFG.LOG_DIR, "attack_queen_b8000_t0.2_r0.068485.csv"),
        help="audit log used to mark which classes were actually reversed",
    )
    parser.add_argument("--budget", type=int, default=8000)
    args = parser.parse_args()

    device = torch.device(CFG.DEVICE)
    victim = load_victim(device)
    _, evalset = get_data("cifar10test", args.budget)
    loader = DataLoader(evalset, batch_size=256, shuffle=False)

    clones = []
    for path in args.clones:
        if not os.path.exists(path):
            print(f"missing, skipping: {path}")
            continue
        clones.append((os.path.basename(path).replace("clone_", "").replace(".pt", ""),
                       load_clone(path, device)))
    if not clones:
        raise SystemExit("no clone checkpoints found; run attack/knockoff.py first")

    n, v_acc, *_ = score(clones[0][1], victim, loader, device)
    results = {name: score(clone, victim, loader, device) for name, clone in clones}
    rev = reversed_per_class(args.audit)

    print(f"\neval n={int(n.sum())}  victim mean acc={float((v_acc * n).sum() / n.sum()):.4f}"
          f"  device={device}")
    header = f"{'cls':>4} {'n':>4} {'victim':>7}"
    for name in results:
        header += f" {name:>18}"
    if rev is not None:
        header += f" {'reversed':>9}"
    print(header)
    print("-" * len(header))

    for c in range(CFG.NUM_CLASSES):
        k = int(n[c])
        line = f"{c:>4} {k:>4} {float(v_acc[c]):>7.3f}"
        for name in results:
            _, _, c_acc, agree = results[name]
            line += f"  {float(c_acc[c]):>7.3f}/{float(agree[c]):<6.3f}"
        if rev is not None:
            line += f" {rev.get(c, 0):>9d}"
        print(line)

    print("-" * len(header))
    line = f"{'all':>4} {int(n.sum()):>4} {float((v_acc * n).sum() / n.sum()):>7.3f}"
    for name in results:
        _, _, c_acc, agree = results[name]
        line += f"  {float((c_acc * n).sum() / n.sum()):>7.3f}/"
        line += f"{float((agree * n).sum() / n.sum()):<6.3f}"
    print(line)
    print("\ncolumns after 'victim' are accuracy/agreement with the victim")
    print("'reversed' = gradient_reverse responses for that class in the QUEEN audit log")


if __name__ == "__main__":
    main()
