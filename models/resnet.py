#resnet- image classifier. we are using 32x32 cifar 10 so basically there will be 10 images of class and this resnet is going to predict the class of the image that is put as a query
"""
Standard ResNet-18, adapted for 32x32 CIFAR images (3x3 first conv, no
initial maxpool -- the ImageNet version downsamples too aggressively
for small images).

Exposes two extra methods QUEEN needs:
    get_feats(x)        -> 512-d feature vector (before the FC head)
    feat_to_softmax(u)  -> softmax(FC(u)), operates on that 512-d vector
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)   # CIFAR: 3x3, stride 1
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    # ---- feature extraction half ----
    def get_feats(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)      # (batch, 512)
        return out

    # ---- classification head half ----
    def feat_to_logits(self, feat):
        return self.fc(feat)

    def feat_to_softmax(self, feat):
        return F.softmax(self.fc(feat), dim=1)

    # ---- normal forward (used during standard training) ----
    def forward(self, x):
        feat = self.get_feats(x)
        return self.feat_to_logits(feat)


def build_model(arch="resnet18", num_classes=10):
    if arch == "resnet18":
        return ResNet18(num_classes=num_classes)
    if arch == "small_cnn":
        from models.small_nets import SmallConvNet
        return SmallConvNet(num_classes=num_classes)
    raise ValueError(f"Unknown arch: {arch}")


if __name__ == "__main__":
    m = build_model()
    x = torch.randn(2, 3, 32, 32)
    feats = m.get_feats(x)
    logits = m.feat_to_logits(feats)
    sm = m.feat_to_softmax(feats)
    print("feats:", feats.shape)     # (2, 512)
    print("logits:", logits.shape)   # (2, 10)
    print("softmax sums:", sm.sum(dim=1))  # ~1.0 each