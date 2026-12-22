"""Optional synthetic bootstrap training on macOS. No training data downloads."""

import random as r
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

r.seed(123)
np.random.seed(123)
torch.manual_seed(123)
cv2.setNumThreads(1)
torch.set_num_threads(4)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(device, flush=True)
base = Path("/System/Library/Fonts")
fonts = [
    "STHeiti Light.ttc",
    "Supplemental/Songti.ttc",
    "Hiragino Sans GB.ttc",
    "Supplemental/Times New Roman.ttf",
    "Supplemental/Arial.ttf",
]
digits = "1234567890+-=() .xaby/%:"
chinese = "根据下列图形选择正确答案试卷年月日班级姓名分数计算题填空小明有多少米数学语文英语一二三四五六七八九十的是在和求解判断下列各式结果面积周长正方形三角形圆半径答题卡左右大小，。？（）"


def atlas(name, alphabet):
    im = Image.new("L", (1024, 1024))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(base / name), 29)
    for y in range(0, 980, 41):
        d.text((0, y), "".join(r.choices(alphabet, k=85)), font=font, fill=255)
    return np.array(im)


printed = [
    atlas(f, digits + chinese if i < 3 else digits + "abcdefghijklmnopqrstuvwxyz")
    for i, f in enumerate(fonts)
]
hands = [
    atlas("Supplemental/" + f, digits + "abcxyz")
    for f in ("Bradley Hand Bold.ttf", "Comic Sans MS.ttf", "Chalkboard.ttc")
]


def crop(src, size, scale):
    n = int(size / scale)
    y, x = r.randrange(1024 - n), r.randrange(1024 - n)
    return cv2.resize(
        src[y : y + n, x : x + n], (size, size), interpolation=cv2.INTER_AREA
    )


def sample():
    n = 128
    p = crop(r.choice(printed), n, r.uniform(0.38, 1.12))
    if r.random() < 0.82:
        y = r.randrange(5, 85)
        p[y : y + r.randrange(25, 90)] = 0
    if r.random() < 0.55:
        y = r.randrange(n)
        cv2.line(p, (0, y), (127, y), 255, r.choice([1, 1, 2]))
    if r.random() < 0.25:
        x = r.randrange(n)
        cv2.line(p, (x, 0), (x, 127), 255, 1)
    h = np.zeros_like(p)
    if r.random() < 0.46:
        h = crop(r.choice(hands), n, r.uniform(0.85, 2.4))
        y = r.randrange(8, 97)
        h[:y] = 0
        h[y + r.randrange(32, 75) :] = 0
        h = cv2.warpAffine(
            h, cv2.getRotationMatrix2D((64, 64), r.uniform(-17, 17), 1), (n, n)
        )
    for _ in range(r.choice([0, 0, 1, 1, 2, 3])):
        x, y = r.randint(0, 120), r.randint(0, 120)
        w = r.choice([1, 2, 2, 3, 4])
        if r.random() < 0.22:
            cv2.ellipse(
                h,
                (x, y),
                (r.randint(9, 52), r.randint(9, 36)),
                r.randrange(180),
                0,
                360,
                255,
                w,
                cv2.LINE_AA,
            )
        else:
            pts = np.random.randint(
                -26, 27, (r.randint(2, 7), 2), dtype=np.int32
            ) + np.int32([x, y])
            cv2.polylines(h, [pts], False, 255, w, cv2.LINE_AA)
    if r.random() < 0.2:
        h[:] = 0
    mat = cv2.getRotationMatrix2D((64, 64), r.uniform(-4, 4), 1)
    p, h = [cv2.warpAffine(a, mat, (128, 128)).astype("f") / 255 for a in (p, h)]
    ink = np.maximum(p * r.uniform(0.55, 1), h * r.uniform(0.22, 1))
    ink = cv2.GaussianBlur(ink, (5, 5), r.uniform(0.1, 1))
    return np.stack([ink, h * (1 - p), p])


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
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c, self.d = (
            block(1, 8),
            block(8, 16),
            block(16, 24),
            block(24, 32),
        )
        self.e, self.f, self.g = block(56, 24), block(40, 16), block(24, 8)
        self.out = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))

        def merge(x, y):
            return torch.cat([F.interpolate(x, scale_factor=2), y], 1)

        return self.out(self.g(merge(self.f(merge(self.e(merge(d, c)), b)), a)))


def train():
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    for i in range(1, 1501):
        batch = torch.from_numpy(np.stack([sample() for _ in range(12)])).to(device)
        opt.zero_grad()
        y = net(batch[:, :1])
        target = batch[:, 1:]
        loss = (
            F.binary_cross_entropy_with_logits(y, target)
            + 1
            - (
                2
                * (y.sigmoid() * target).sum((0, 2, 3))
                / (y.sigmoid() + target).sum((0, 2, 3)).clamp_min(1)
            ).mean()
        )
        loss.backward()
        opt.step()
        if i % 50 == 0:
            print(i, loss.item(), flush=True)
        if i in (200, 500, 1000, 1500):
            torch.save(net.state_dict(), f"models/step{i}.pt")
        if i == 1000:
            opt.param_groups[0]["lr"] = 0.001


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        train()
    else:
        net = Net()
        net.load_state_dict(
            torch.load(sys.argv[1], map_location="cpu", weights_only=True)
        )
        torch.onnx.export(
            net.eval(),
            torch.zeros(1, 1, 384, 384),
            "models/eraser.onnx",
            input_names=["ink"],
            output_names=["logits"],
            opset_version=18,
            external_data=False,
        )
