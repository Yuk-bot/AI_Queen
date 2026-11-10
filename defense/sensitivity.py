"""
Offline sensitivity analysis (Algorithm 1 in the paper). Three stages,
each cached so re-running this script is cheap after the first pass:

  1. Extract 512-d victim features for all of CIFAR-10 train.
  2. Train the mapping network (512 -> 2) with supervised contrastive loss.
  3. Map all features to 2-D, compute per-class cluster center + avg
     distance from that center. These are the numbers QUEEN checks
     every query against.


"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm, trange

from config import CFG, ensure_dirs
from models.resnet import build_model
from models.mapping_net import MappingNet
from losses import SupervisedContrastiveLoss

FEATURES_PATH = os.path.join(CFG.CKPT_DIR, "train_features.pt")
FEATURES_2D_PATH = os.path.join(CFG.CKPT_DIR, "train_features_2d.pt")
FEATURE_PLOT_PATH = os.path.join(CFG.CKPT_DIR, "feature_2d_map.png")


# ---------------------------------------------------------------- stage 1
@torch.no_grad()
def extract_features(device):
    if os.path.exists(FEATURES_PATH):
        print("=> Cached victim features found, loading...")
        d = torch.load(FEATURES_PATH)
        return d["features"], d["labels"]

    print("=> No cached features. Extracting from victim model...")
    victim = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES).to(device)
    victim.load_state_dict(torch.load(CFG.VICTIM_CKPT, map_location=device))
    victim.eval()

    tf = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_set = torchvision.datasets.CIFAR10(CFG.DATA_DIR, train=True, download=True, transform=tf)
    loader = DataLoader(train_set, batch_size=256, shuffle=False, num_workers=CFG.NUM_WORKERS)

    all_feats, all_labels = [], []
    for x, y in tqdm(loader, desc="Extracting features"):
        x = x.to(device)
        feats = victim.get_feats(x).detach().cpu()
        all_feats.append(feats)
        all_labels.append(y)

    features = torch.cat(all_feats, dim=0)
    labels = torch.cat(all_labels, dim=0)
    torch.save({"features": features, "labels": labels}, FEATURES_PATH)
    print(f"=> Saved features: {features.shape}")
    return features, labels


# ---------------------------------------------------------------- stage 2
def train_mapping_net(features, labels, device):
    if os.path.exists(CFG.MAPPING_NET_CKPT):
        print("=> Cached mapping network found, loading...")
        net = MappingNet(CFG.MAP_IN_DIM, CFG.MAP_OUT_DIM, CFG.MAP_NUM_LAYERS).to(device)
        net.load_state_dict(torch.load(CFG.MAPPING_NET_CKPT, map_location=device))
        return net

    print("=> No cached mapping network. Training from scratch...")
    net = MappingNet(CFG.MAP_IN_DIM, CFG.MAP_OUT_DIM, CFG.MAP_NUM_LAYERS).to(device)
    optimizer = optim.SGD(net.parameters(), lr=CFG.MAP_LR, momentum=0.9, weight_decay=1e-4)
    criterion = SupervisedContrastiveLoss(temperature=CFG.SUPCON_TEMPERATURE)

    dataset = TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=CFG.MAP_BATCH_SIZE, shuffle=True)

    net.train()
    for epoch in trange(CFG.MAP_EPOCHS, desc="Training mapping net"):
        running_loss, n_batches = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            z = net(xb)
            loss = criterion(z, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1}/{CFG.MAP_EPOCHS} loss {running_loss / n_batches:.4f}")

    torch.save(net.state_dict(), CFG.MAPPING_NET_CKPT)
    print(f"=> Saved mapping network to {CFG.MAPPING_NET_CKPT}")
    return net


# ---------------------------------------------------------------- stage 3
@torch.no_grad()
def compute_centers_and_plot(net, features, labels, device):
    net.eval()
    loader = DataLoader(TensorDataset(features, labels), batch_size=2000, shuffle=False)

    feats_2d, all_labels = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        z = net(xb).cpu()
        feats_2d.append(z)
        all_labels.append(yb)
    feats_2d = torch.cat(feats_2d, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    torch.save({"features_2d": feats_2d, "labels": all_labels}, FEATURES_2D_PATH)

    centers = torch.zeros(CFG.NUM_CLASSES, CFG.MAP_OUT_DIM)
    avg_dist = torch.zeros(CFG.NUM_CLASSES)
    for c in range(CFG.NUM_CLASSES):
        mask = all_labels == c
        class_feats = feats_2d[mask]
        center = class_feats.mean(dim=0)
        centers[c] = center
        avg_dist[c] = torch.norm(class_feats - center, dim=1).mean()

    # 512-d centers are needed by feature perturbation (Algorithm 4), which
    # moves the feature toward another class center and reuses the linear head.
    centers_feat = torch.zeros(CFG.NUM_CLASSES, CFG.MAP_IN_DIM)
    avg_dist_feat = torch.zeros(CFG.NUM_CLASSES)
    for c in range(CFG.NUM_CLASSES):
        mask = all_labels == c
        class_feats = features[mask]
        center = class_feats.mean(dim=0)
        centers_feat[c] = center
        avg_dist_feat[c] = torch.norm(class_feats - center, dim=1).mean()

    torch.save(
        {
            "centers": centers,
            "avg_dist": avg_dist,
            "centers_feat": centers_feat,
            "avg_dist_feat": avg_dist_feat,
        },
        CFG.CENTERS_CKPT,
    )
    print(f"=> Saved cluster centers + avg distances to {CFG.CENTERS_CKPT}")
    for c in range(CFG.NUM_CLASSES):
        print(f"   class {c}: center={centers[c].tolist()}, avg_dist={avg_dist[c]:.4f}")

    # sanity-check plot: you should see 10 visually separated clusters
    plt.figure(figsize=(6, 6))
    plt.scatter(feats_2d[:, 0], feats_2d[:, 1], c=all_labels, s=2, cmap="tab10")
    plt.title("2D feature map (sanity check: expect 10 separated clusters)")
    plt.savefig(FEATURE_PLOT_PATH, dpi=120)
    print(f"=> Saved sanity-check plot to {FEATURE_PLOT_PATH}")

    return centers, avg_dist


def main():
    ensure_dirs()
    device = CFG.DEVICE
    assert os.path.exists(CFG.VICTIM_CKPT), \
        "Victim checkpoint not found. Run victim/train_victim.py first."

    features, labels = extract_features(device)
    net = train_mapping_net(features, labels, device)
    compute_centers_and_plot(net, features, labels, device)
    print("\nSensitivity analysis complete.")


if __name__ == "__main__":
    main()