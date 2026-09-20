"""
Train the protectee (victim) model on CIFAR-10.

Run:
    python -m victim.train_victim
Or just:
    python victim/train_victim.py

Saves the best checkpoint (by test accuracy) to CFG.VICTIM_CKPT.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CFG, ensure_dirs
from models.resnet import build_model


def get_dataloaders():
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(CFG.DATA_DIR, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(CFG.DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=CFG.VICTIM_BATCH_SIZE, shuffle=True,
                               num_workers=CFG.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                              num_workers=CFG.NUM_WORKERS, pin_memory=True)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
        pbar.set_postfix(loss=total_loss / total, acc=correct / total)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


def main():
    ensure_dirs()
    torch.manual_seed(CFG.SEED)
    device = CFG.DEVICE
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders()
    model = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=CFG.VICTIM_LR,
                           momentum=CFG.VICTIM_MOMENTUM, weight_decay=CFG.VICTIM_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.VICTIM_EPOCHS)

    best_acc = 0.0
    for epoch in range(1, CFG.VICTIM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:3d}/{CFG.VICTIM_EPOCHS} | "
              f"train_loss {train_loss:.4f} | train_acc {train_acc:.4f} | test_acc {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), CFG.VICTIM_CKPT)
            print(f"  -> saved new best checkpoint ({best_acc:.4f}) to {CFG.VICTIM_CKPT}")

    print(f"\nDone. Best test accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()