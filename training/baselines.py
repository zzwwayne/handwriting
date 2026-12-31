"""Binary segmentation backbones. RGB in, one handwriting logit per pixel."""

import torch
from torch import nn
from torch.nn import functional as F

from training import extra_models


def conv_pair(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3),
        nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3),
        nn.ReLU(inplace=True),
    )


def center(x, h, w):
    i, j = (x.size(-2) - h) // 2, (x.size(-1) - w) // 2
    return x[..., i : i + h, j : j + w]


class UNet(nn.Module):
    """Ronneberger et al. 2015, valid convolutions and mirrored boundaries."""

    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList(
            conv_pair(a, b)
            for a, b in zip([3, 64, 128, 256, 512], [64, 128, 256, 512, 1024])
        )
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(c, c // 2, 2, stride=2) for c in [1024, 512, 256, 128]
        )
        self.decode = nn.ModuleList(conv_pair(c, c // 2) for c in [1024, 512, 256, 128])
        self.head = nn.Conv2d(64, 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h, w = x.shape[-2:]

        # 316 -> 132 for 128px labels. Preserve exact skip alignment.
        def halo(n):
            extra = (4 - n) % 16
            return 92 + extra // 2, 92 + extra - extra // 2

        x = F.pad(x, (*halo(w), *halo(h)), mode="reflect")
        skip = []
        for block in self.down[:-1]:
            x = block(x)
            skip.append(x)
            x = F.max_pool2d(x, 2)
        x = self.down[-1](x)
        for up, block, s in zip(self.up, self.decode, reversed(skip)):
            x = up(x)
            x = block(torch.cat([center(s, *x.shape[-2:]), x], 1))
        return center(self.head(x), h, w)


class Bottleneck(nn.Module):
    def __init__(self, a, b, kind="regular", d=1, drop=0.1):
        super().__init__()
        self.kind = kind
        k = 2 if kind == "down" else 1
        m = a // 4
        if kind == "up":
            self.project = nn.Sequential(
                nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b)
            )
            spatial = nn.ConvTranspose2d(m, m, 3, 2, 1, output_padding=1, bias=False)
        elif kind == "asym":
            spatial = nn.Sequential(
                nn.Conv2d(m, m, (5, 1), padding=(2, 0), bias=False),
                nn.Conv2d(m, m, (1, 5), padding=(0, 2), bias=False),
            )
        else:
            spatial = nn.Conv2d(m, m, 3, padding=d, dilation=d, bias=False)
        self.path = nn.Sequential(
            nn.Conv2d(a, m, k, k, bias=False),
            nn.BatchNorm2d(m),
            nn.PReLU(m),
            spatial,
            nn.BatchNorm2d(m),
            nn.PReLU(m),
            nn.Conv2d(m, b, 1, bias=False),
            nn.BatchNorm2d(b),
            nn.Dropout2d(drop),
        )
        self.act = nn.PReLU(b)

    def forward(self, x, indices=None):
        y = self.path(x)
        if self.kind == "down":
            z, idx = F.max_pool2d(x, 2, return_indices=True)
            z = F.pad(z, (0, 0, 0, 0, 0, y.shape[1] - z.shape[1]))
            return self.act(y + z), idx
        if self.kind == "up":
            x = F.max_unpool2d(self.project(x), indices, 2)
        return self.act(x + y)


class ENet(nn.Module):
    """Paszke et al. 2016, Table 1."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 13, 3, 2, 1, bias=False)
        self.start = nn.Sequential(nn.BatchNorm2d(16), nn.PReLU(16))
        self.down1 = Bottleneck(16, 64, "down", drop=0.01)
        self.s1 = nn.Sequential(*(Bottleneck(64, 64, drop=0.01) for _ in range(4)))
        self.down2 = Bottleneck(64, 128, "down")
        layers = []
        for dilation in [2, 8, 2, 8]:
            layers.extend(
                [
                    Bottleneck(128, 128),
                    Bottleneck(128, 128, d=dilation),
                    Bottleneck(128, 128, "asym"),
                    Bottleneck(128, 128, d=2 * dilation),
                ]
            )
        self.s23 = nn.Sequential(*layers)
        self.up4 = Bottleneck(128, 64, "up")
        self.s4 = nn.Sequential(Bottleneck(64, 64), Bottleneck(64, 64))
        self.up5 = Bottleneck(64, 16, "up")
        self.s5 = Bottleneck(16, 16)
        self.out = nn.ConvTranspose2d(16, 1, 3, 2, 1, output_padding=1)

    def forward(self, x):
        x = self.start(torch.cat([self.conv(x), F.max_pool2d(x, 2)], 1))
        x, i = self.down1(x)
        x, j = self.down2(self.s1(x))
        x = self.s4(self.up4(self.s23(x), j))
        return self.out(self.s5(self.up5(x, i)))


def cbr(a, b, k=1, s=1, g=1, d=1, activate=True):
    layers = [
        nn.Conv2d(a, b, k, s, d * (k // 2), dilation=d, groups=g, bias=False),
        nn.BatchNorm2d(b),
    ]
    if activate:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def separable(a, b, s=1):
    return nn.Sequential(cbr(a, a, 3, s, a, activate=False), cbr(a, b))


class Inverted(nn.Module):
    def __init__(self, a, b, s):
        super().__init__()
        m = 6 * a
        self.transform = nn.Sequential(
            cbr(a, m), cbr(m, m, 3, s, m), cbr(m, b, activate=False)
        )
        self.skip = s == 1 and a == b

    def forward(self, x):
        y = self.transform(x)
        return y + x if self.skip else y


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class FastSCNN(nn.Module):
    """Poudel et al. 2019, Tables 1–3."""

    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(
            cbr(3, 32, 3, 2), separable(32, 48, 2), separable(48, 64, 2)
        )
        blocks = []
        for a, b, s in [(64, 64, 2), (64, 96, 2), (96, 128, 1)]:
            blocks.extend([Inverted(a, b, s), Inverted(b, b, 1), Inverted(b, b, 1)])
        self.deep = nn.Sequential(*blocks)
        self.pools = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(n), cbr(128, 32)) for n in (1, 2, 3, 6)
        )
        self.ppm = cbr(256, 128)
        self.low = nn.Sequential(
            cbr(128, 128, 3, g=128, d=4), cbr(128, 128, activate=False)
        )
        self.high = cbr(64, 128, activate=False)
        self.head = nn.Sequential(
            separable(128, 128),
            separable(128, 128),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, x):
        high = self.down(x)
        y = self.deep(high)
        low = self.ppm(
            torch.cat([y] + [resize(pool(y), y.shape[-2:]) for pool in self.pools], 1)
        )
        z = F.relu(self.high(high) + self.low(resize(low, high.shape[-2:])))
        return resize(self.head(z), x.shape[-2:])


class Original(nn.Module):
    """Same project backbone with an RGB input and a single supervised mask."""

    def __init__(self, refine=False):
        super().__init__()
        from training.network import Net

        self.net = Net(refine=refine, attention=refine)
        self.net.a[0] = nn.Conv2d(3, 8, 3, padding=1)
        self.net.out = nn.Conv2d(8, 1, 1)
        if refine:
            self.net.detail[0] = nn.Conv2d(4, 8, 3, padding=1)
            self.net.detail[-1] = nn.Conv2d(8, 1, 1)
            nn.init.zeros_(self.net.detail[-1].weight)
            nn.init.zeros_(self.net.detail[-1].bias)

    def forward(self, x):
        return self.net(x)


class Ours(Original):
    def __init__(self):
        super().__init__(refine=True)


def model(name):
    if name in extra_models.NAMES:
        return extra_models.create(name)
    models = {
        "unet": UNet,
        "enet": ENet,
        "fastscnn": FastSCNN,
        "ours": Ours,
        "original": Original,
    }
    return models[name]()
