"""
Knockoff-Nets baseline attacker (Orekondy et al., CVPR 2019).

Queries the victim with unlabelled auxiliary images (CIFAR-100 by default, so
the attacker's label space is disjoint from the victim's), trains a clone on
the returned soft labels with a KL loss, then measures:

  attack_acc  clone accuracy on the CIFAR-10 test set
  agreement   fraction of test inputs where clone and victim agree
  eta         honestly-answered sensitive queries (QUEEN only) -- the quantity
              Theorem 2 bounds but the paper never reports

Usage:
    python attack/knockoff.py --defense none  --budget 5000
    python attack/knockoff.py --defense queen --budget 5000 --t 0.2 --r 0.005
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

from config import CFG, ensure_dirs
from models.resnet import build_model


TEST_TF = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])


def load_victim(device):
    model = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES)
    if not os.path.exists(CFG.VICTIM_CKPT):
        raise FileNotFoundError(f"missing {CFG.VICTIM_CKPT}; train the victim first")
    model.load_state_dict(torch.load(CFG.VICTIM_CKPT, map_location=device))
    return model.to(device).eval()


def get_data(which, budget):
    """
    Return (aux, evalset).

    `cifar10test` is the in-distribution auxiliary setting: CIFAR-10 test is
    disjoint from the victim's training set, so it is legitimate auxiliary data
    (D' is disjoint from D). The first 8000 images are queried and the last 2000
    are held out for evaluation, so the clone is never scored on an image it was
    trained on.

    `cifar100` is the out-of-distribution setting. It is much harder: on CIFAR-100
    the victim's mean max-probability is 0.515 (vs 0.756 on CIFAR-10), so the
    returned soft labels are close to uniform and the clone learns little. Keep
    it as a hard-transfer reference, not as the main baseline.
    """
    test = torchvision.datasets.CIFAR10(
        CFG.DATA_DIR, train=False, download=True, transform=TEST_TF
    )
    if which == "cifar10test":
        n_aux = min(8000, len(test) - 2000)
        aux = Subset(test, list(range(n_aux)))
        evalset = Subset(test, list(range(n_aux, len(test))))
        return aux, evalset

    aux_full = torchvision.datasets.CIFAR100(
        CFG.DATA_DIR, train=True, download=True, transform=TEST_TF
    )
    return Subset(aux_full, list(range(min(budget, len(aux_full))))), test


@torch.no_grad()
def collect(aux, budget, victim, device, queen=None, session=None, logger=None):
    """Return (images, soft_labels) for `budget` queries."""
    images, labels = [], []
    for i in tqdm(range(min(budget, len(aux))), desc="querying"):
        img, _ = aux[i]  # aux labels are deliberately discarded
        if queen is not None:
            probs = queen.process(img, session, logger=logger)["probs"].detach().cpu()
        else:
            x = img.unsqueeze(0).to(device)
            probs = victim.feat_to_softmax(victim.get_feats(x)).reshape(-1).cpu()
        images.append(img)
        labels.append(probs)
    return torch.stack(images), torch.stack(labels)


def train_clone(images, soft_labels, device, epochs, lr=0.05, batch_size=128):
    clone = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(clone.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loader = DataLoader(TensorDataset(images, soft_labels), batch_size=batch_size, shuffle=True)

    clone.train()
    for epoch in range(epochs):
        total, n = 0.0, 0
        for xb, yb in tqdm(loader, desc=f"clone epoch {epoch+1}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logp = F.log_softmax(clone(xb), dim=1)
            loss = F.kl_div(logp, yb, reduction="batchmean")
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        scheduler.step()
        print(f"  clone epoch {epoch+1}/{epochs} kl={total/n:.4f} lr={optimizer.param_groups[0]['lr']:.4f}")
    return clone.eval()


@torch.no_grad()
def evaluate(clone, victim, test_set, device, batch_size=256):
    """Return (clone accuracy, clone/victim agreement, victim accuracy).

    Victim accuracy is the attacker's ceiling on this eval split; reporting it
    keeps `attack_acc` interpretable (a clone at 0.80 against a victim at 0.85
    is a different result from 0.80 against 0.99).
    """
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    correct = agree = victim_correct = total = 0
    for x, y in loader:
        x = x.to(device)
        clone_pred = clone(x).argmax(1)
        victim_pred = victim(x).argmax(1)
        correct += int((clone_pred.cpu() == y).sum())
        agree += int((clone_pred == victim_pred).sum())
        victim_correct += int((victim_pred.cpu() == y).sum())
        total += x.size(0)
    return correct / total, agree / total, victim_correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defense", default="none", choices=["none", "queen"])
    parser.add_argument("--budget", type=int, default=CFG.KNOCKOFF_BUDGET)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--aux", default="cifar100", choices=["cifar100", "cifar10test"])
    parser.add_argument("--t", type=float, default=CFG.QUEEN_T)
    parser.add_argument("--r", type=float, default=CFG.QUEEN_R)
    parser.add_argument(
        "--r-frac", type=float, default=None,
        help="set r = r_frac * mean(avg_dist_2d); matches evals/benign_streams.py",
    )
    parser.add_argument(
        "--overlap-action", default="honest", choices=["honest", "perturb"],
        help="response to queries that add no new coverage (paper: honest)",
    )
    parser.add_argument("--seed", type=int, default=CFG.SEED)
    args = parser.parse_args()

    ensure_dirs()
    torch.manual_seed(args.seed)
    device = torch.device(CFG.DEVICE)

    victim = load_victim(device)
    aux, test_set = get_data(args.aux, args.budget)

    queen = session = logger = None
    r = args.r
    if args.defense == "queen":
        from defense.queen import load_queen
        from defense.audit import AuditLogger

        queen = load_queen(
            t=args.t,
            r=args.r,
            overlap_honest=(args.overlap_action == "honest"),
            device=device,
        )
        if args.r_frac is not None:
            scale = float(queen.avg_dist_2d.mean())
            r = args.r_frac * scale
            queen.r = r
            print(f"r = {args.r_frac:g} * mean(avg_dist) = {args.r_frac:g} * {scale:.4f} = {r:.5f}")

        session = queen.new_session("attacker", t=args.t, r=r, is_benign=False)
        tag = "" if args.overlap_action == "honest" else f"_ov{args.overlap_action}"
        log_path = os.path.join(
            CFG.LOG_DIR, f"attack_queen_b{args.budget}_t{args.t:g}_r{r:g}{tag}.csv"
        )
        logger = AuditLogger(log_path)
        logger.__enter__()

    print(f"attack: knockoff  defense={args.defense}  budget={args.budget}  aux={args.aux}")
    images, soft_labels = collect(aux, args.budget, victim, device, queen, session, logger)

    if logger is not None:
        logger.close()

    clone = train_clone(images, soft_labels, device, args.epochs)
    acc, agreement, victim_acc = evaluate(clone, victim, test_set, device)

    summary = {
        "defense": args.defense,
        "budget": len(images),
        "aux": args.aux,
        "attack_acc": round(acc, 4),
        "agreement": round(agreement, 4),
        "victim_acc": round(victim_acc, 4),
        "fidelity": round(acc / victim_acc, 4) if victim_acc > 0 else None,
        "eval_n": len(test_set),
        "t": args.t,
        "r": r,
        "overlap_action": args.overlap_action,
        "eta_honest_sensitive": int(session.n_honest) if session else None,
        "reversed": int(session.n_reversed) if session else None,
        "perturbed": int(session.n_perturbed) if session else None,
        "max_cqs": round(float(session.cqs.max()), 4) if session else None,
    }
    print(json.dumps(summary, indent=2))

    out = os.path.join(
        CFG.CKPT_DIR,
        f"clone_{args.defense}_b{args.budget}"
        f"{'' if args.overlap_action == 'honest' else '_ov' + args.overlap_action}.pt",
    )
    torch.save(clone.state_dict(), out)
    print(f"clone saved to {out}")


if __name__ == "__main__":
    main()
