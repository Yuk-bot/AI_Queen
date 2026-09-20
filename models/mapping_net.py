"""
Maps the victim's 512-d feature vector down to 2-D. Trained with
supervised contrastive loss so that the 2-D map preserves the property
that matters for QUEEN: same-class points cluster together, so a
cluster center and a radius are meaningful in this space.
"""
import torch.nn as nn


class MappingNet(nn.Module):
    def __init__(self, in_dim=512, out_dim=2, num_layers=4):
        """
        Steps down from in_dim to out_dim over num_layers linear layers,
        halving the width each step (clamped so it never goes below out_dim).
        e.g. in_dim=512, num_layers=4 -> 512 -> 256 -> 128 -> 64 -> 2
        """
        super().__init__()
        dims = [in_dim]
        cur = in_dim
        for _ in range(num_layers - 1):
            cur = max(cur // 2, out_dim)
            dims.append(cur)
        dims.append(out_dim)

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:          # no BN/activation after the final layer
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    import torch
    m = MappingNet(512, 2, 4)
    print(m)
    x = torch.randn(8, 512)
    out = m(x)
    print("output shape:", out.shape)   # (8, 2)