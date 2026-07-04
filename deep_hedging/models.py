"""Neural hedging policy."""

import torch.nn as nn

class HedgingMLP(nn.Module):
    def __init__(self, n_features: int = 3, hidden=(64, 64)):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)
