"""
Train CFG.NUM_SHADOWS weak shadow models, each on its own disjoint
subset of CIFAR-10 train, each for only CFG.SHADOW_EPOCHS epoch(s).
These simulate an attacker's clone at an early, unfinished stage of
training -- that's the point of gradient reverse (queen.py uses their
average prediction to guess which way the real thief's gradient points).

Run:
    python defense/shadow.py
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import CFG, ensure_dirs
from models.small_nets import build_shadow_model


def get_disjoint_subsets(train_set, num_shadows, seed=CFG.SEED):
    g = torch.Generator().manual_seed(seed)
    n = len(train_set)
    perm = torch.randperm(n, generator=g).tolist()
    chunk = n // num_shadows
    subsets = []
    for i in range(num_shadows):
        idxs = perm[i * chunk: (i + 1) * chunk]
        subsets.append(Subset(train_set, idxs))
    return subsets


def train_one_shadow(shadow_id, subset, device):
    tf_loader = DataLoader(subset, batch_size=CFG.SHADOW_BATCH_SIZE, shuffle=True,
                            num_workers=CFG.NUM_WORKERS)

    model = build_shadow_model(CFG.SHADOW_ARCH, CFG.NUM_CLASSES).to(device)
    optimizer = optim.SGD(model.parameters(), lr=CFG.SHADOW_LR, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(CFG.SHADOW_EPOCHS):
        correct, total, running_loss = 0, 0, 0.0
        pbar = tqdm(tf_loader, desc=f"shadow {shadow_id} epoch {epoch+1}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
            pbar.set_postfix(loss=running_loss / total, acc=correct / total)

    save_path = os.path.join(CFG.SHADOW_DIR, f"shadow_{shadow_id}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"shadow {shadow_id}: trained on {len(subset)} samples, "
          f"final train_acc={correct/total:.4f} -> saved to {save_path}")
    return model


def main():
    ensure_dirs()
    device = CFG.DEVICE
    torch.manual_seed(CFG.SEED)

    tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_set = torchvision.datasets.CIFAR10(CFG.DATA_DIR, train=True, download=True, transform=tf)
    subsets = get_disjoint_subsets(train_set, CFG.NUM_SHADOWS)

    print(f"Training {CFG.NUM_SHADOWS} shadow models, "
          f"{len(subsets[0])} samples each, {CFG.SHADOW_EPOCHS} epoch(s) each.")

    for i, subset in enumerate(subsets):
        shadow_path = os.path.join(CFG.SHADOW_DIR, f"shadow_{i}.pt")
        if os.path.exists(shadow_path):
            print(f"shadow {i} already exists, skipping ({shadow_path})")
            continue
        train_one_shadow(i, subset, device)

    print("\nAll shadow models ready.")


if __name__ == "__main__":
    main()