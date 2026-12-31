"""Small two-logit U-Net. All experimental blocks are opt-in."""
import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class Net(nn.Module):
    def __init__(self, refine=False, attention=False):
        super().__init__()
        self.a, self.b, self.c, self.d = (
            block(1, 8),
            block(8, 16),
            block(16, 24),
            block(24, 32),
        )
        self.e, self.f, self.g = block(56, 24), block(40, 16), block(24, 8)
        self.out = nn.Conv2d(8, 2, 1)
        if refine:
            self.detail = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
                nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.ReLU(),
                nn.Conv2d(8, 2, 1),
            )
            # A warm start must preserve the baseline's logits exactly.
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)
        if attention:
            self.gate = nn.Conv1d(1, 1, 3, padding=1, bias=False)
            nn.init.zeros_(self.gate.weight)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        if hasattr(self, "gate"):
            desc = d.mean((2, 3)).unsqueeze(1)
            gain = 2 * self.gate(desc).sigmoid()
            d = d * gain.transpose(1, 2).unsqueeze(-1)

        def merge(x, y):
            return torch.cat([F.interpolate(x, scale_factor=2), y], 1)

        logits = self.out(self.g(merge(self.f(merge(self.e(merge(d, c)), b)), a)))
        if hasattr(self, "detail"):
            logits = logits + self.detail(torch.cat((x, logits.sigmoid()), 1))
        return logits


def objective(y, target, protect=0.0):
    prob = y.sigmoid()
    dims = (0, 2, 3)
    dice = 2 * (prob * target).sum(dims) / (prob + target).sum(dims).clamp_min(1)
    loss = F.binary_cross_entropy_with_logits(y, target) + 1 - dice.mean()
    if protect:
        # Penalize handwriting confidence on visible, unchanged print.
        printed = target[:, 1] * (1 - target[:, 0])
        loss += protect * (prob[:, 0] * printed).sum() / printed.sum().clamp_min(1)
    return loss
