
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    # ---- feature extraction half (128-d) ----
    def get_feats(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv2(x)))   # 16x16 -> 8x8
        x = self.pool(F.relu(self.conv3(x)))   # 8x8   -> 4x4
        x = torch.flatten(x, 1)
        return F.relu(self.fc1(x))

    # ---- classification head half ----
    def feat_to_logits(self, feat):
        return self.fc2(feat)

    def feat_to_softmax(self, feat):
        return F.softmax(self.fc2(feat), dim=1)

    def forward(self, x):
        return self.feat_to_logits(self.get_feats(x))


def build_shadow_model(arch="resnet_small", num_classes=10):
    if arch == "resnet_small":
        return SmallConvNet(num_classes=num_classes)
    raise ValueError(f"Unknown shadow arch: {arch}")


if __name__ == "__main__":
    m = build_shadow_model()
    x = torch.randn(2, 3, 32, 32)
    out = m(x)
    print("logits shape:", out.shape)          # (2, 10)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"shadow params: {n_params:,}  (compare to ResNet-18's ~11M)")