
import csv
import os
import sys
import subprocess
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.resnet import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "victim_best.pt")
FINAL_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "victim_last.pt")
METRICS_PATH = os.path.join(CHECKPOINT_DIR, "training_metrics.csv")
EPOCHS = 200
BATCH_SIZE = 64
NUM_WORKERS = 1
NUM_CLASSES = 10
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = DEVICE.type == "cuda"
GPU_PAUSE_SECONDS = 0.10
MAX_GPU_TEMPERATURE_C = 85


def get_gpu_temperature():
    if DEVICE.type != "cuda":
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (FileNotFoundError, IndexError, ValueError, subprocess.CalledProcessError):
        return None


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

    train_set = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)

    loader_options = {
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "persistent_workers": NUM_WORKERS > 0,
    }
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, **loader_options)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, **loader_options)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x, y = x.to(device, non_blocking=PIN_MEMORY), y.to(device, non_blocking=PIN_MEMORY)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            time.sleep(GPU_PAUSE_SECONDS)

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
        x, y = x.to(device, non_blocking=PIN_MEMORY), y.to(device, non_blocking=PIN_MEMORY)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    device = DEVICE
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print(f"Using device: {device}")
    print(f"Training for {EPOCHS} epochs with {NUM_WORKERS} data workers")

    train_loader, test_loader = get_dataloaders()
    model = build_model("resnet18", NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_acc = 0.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        gpu_temperature = get_gpu_temperature()
        if gpu_temperature is not None:
            print(f"GPU temperature: {gpu_temperature} C")
            if gpu_temperature >= MAX_GPU_TEMPERATURE_C:
                raise RuntimeError(
                    f"GPU temperature reached {gpu_temperature} C; "
                    "training stopped for safety."
                )
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device
        )
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"train_loss {train_loss:.4f} | train_acc {train_acc:.4f} | "
              f"test_acc {test_acc:.4f} ({test_acc * 100:.2f}%)")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        with open(METRICS_PATH, "w", newline="") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  -> saved new best checkpoint ({best_acc * 100:.2f}%) to {CHECKPOINT_PATH}")

    torch.save(model.state_dict(), FINAL_CHECKPOINT_PATH)
    print(f"\nDone. Best test accuracy: {best_acc * 100:.2f}%")
    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Final checkpoint saved to {FINAL_CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()