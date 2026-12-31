"""Check saved first/last weights and compare the matched CPU experiments."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from training import baselines
from training.compare_cpu import NAMES, load_run, summarize


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def check(name, base, run):
    old, ids, counts = load_run(base / name)
    new, new_ids, new_counts = load_run(run / name)
    assert ids == new_ids and np.array_equal(counts[:, 2], new_counts[:, 2])
    assert old["epochs"] == 1 and new["epochs"] > 1
    for key in ["device", "threads", "params", "train", "lr", "name", "torch"]:
        assert old[key] == new[key], (name, key)
    folder = run / name
    epoch_count = new["epochs"]
    first = equal(weights(base / name / "model.pt"), weights(folder / "epoch-01.pt"))
    final = weights(folder / "model.pt")
    assert equal(final, weights(folder / f"epoch-{epoch_count:02d}.pt"))
    assert all(torch.isfinite(t).all() for t in final.values())
    model = baselines.model(name).eval()
    model.load_state_dict(final)
    with torch.no_grad():
        y = model(torch.rand(1, 3, 128, 128))
        assert y.shape == (1, 1, 128, 128) and torch.isfinite(y).all()
    with (folder / "loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = new["train"] // 2
    assert [int(row["step"]) for row in rows] == list(range(1, epoch_count * steps + 1))
    means = (
        np.array([float(row["loss"]) for row in rows])
        .reshape(epoch_count, steps)
        .mean(1)
    )
    assert np.isfinite(means).all()
    print(name, "first epoch matches:", first, "loss:", means.round(4))
    return old, new, first, means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("runs/inoob"))
    parser.add_argument("--run", type=Path, default=Path("runs/inoob10"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    summary = [check(name, args.base, args.run) for name in NAMES]
    summarize(args.run)
    n = summary[0][1]["epochs"]
    with (args.run / "epoch_loss.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *NAMES])
        for i in range(n):
            writer.writerow([i + 1, *[round(r[3][i], 6) for r in summary]])
    with (args.run / "report.md").open("a") as f:
        f.write(f"\n## 第 1 轮和第 {n} 轮对照\n\n")
        f.write(
            "第 1 轮指标来自上一次单轮实验，最后一列逐张量检查其权重与本次第一轮是否完全相同。差值使用未舍入的指标计算。\n\n"
        )
        f.write(
            f"|模型|初始 F1 (%)|第 {n} 轮 F1 (%)|F1 增减（百分点）|IoU 增减（百分点）|首轮权重相同|\n|---|---:|---:|---:|---:|---|\n"
        )
        for old, new, same, _ in sorted(summary, key=lambda r: -r[1]["f1"]):
            f.write(
                f"|{NAMES[new['name']]}|{old['f1'] * 100:.2f}|{new['f1'] * 100:.2f}|{100 * (new['f1'] - old['f1']):+.2f}|{100 * (new['iou'] - old['iou']):+.2f}|{'是' if same else '否'}|\n"
            )
        f.write(
            "\n每轮 357 步，每批 2 张图块。Adam 学习率为 U-Net 0.0001，其他网络 0.001。统一使用正类权重为 4 的二元交叉熵与 Dice 损失。只比较末轮权重，不按验证分数挑选轮次。\n\n"
        )
        f.write(
            "原骨干与细化版在本实验中均改为 RGB 输入、单通道输出。权重适用于 baselines.py，不能直接替换现有双通道 ONNX。\n"
        )


if __name__ == "__main__":
    main()
