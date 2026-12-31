"""Check archived metrics and aggregate the 10-epoch matched comparison."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from training import baselines
from training.compare_cpu import NAMES, load_run
from training.compare_epochs import equal, weights

EXTRA = {
    "egeunet": "EGE-UNet",
    "malunet": "MALUNet",
    "espnet": "ESPNet",
    "lednet": "LEDNet",
}
LABELS = {**NAMES, **EXTRA}


def verify(folder, info):
    with (folder / "loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = info["train"] // 2
    if [int(r["step"]) for r in rows] != list(range(1, steps * 10 + 1)):
        raise ValueError(f"Incomplete training log for {folder}")
    losses = np.array([float(r["loss"]) for r in rows]).reshape(10, steps)
    if not np.isfinite(losses).all():
        raise ValueError(f"Nonfinite training loss at {folder}")
    for i in range(1, 11):
        if not (folder / f"epoch-{i:02}.pt").is_file():
            raise FileNotFoundError(f"{folder} epoch {i}")
    model = baselines.model(info["name"]).cpu().eval()
    state = weights(folder / "model.pt")
    if not equal(state, weights(folder / "epoch-10.pt")):
        raise ValueError(f"Checkpoint mismatch at {folder}")
    model.load_state_dict(state)
    if sum(p.numel() for p in model.parameters()) != info["params"]:
        raise ValueError(f"Parameter count mismatch at {folder}")
    with torch.inference_mode():
        y = model(torch.rand(1, 3, 192, 256))
        if y.shape != (1, 1, 192, 256) or not torch.isfinite(y).all():
            raise ValueError(f"Invalid model output for {folder}")
    return losses.mean(1)


def combine(base, extra):
    torch.set_num_threads(2)
    rows = []
    losses = {}
    reference = None
    idx = np.random.default_rng(413).integers(0, 100, (5000, 100))
    for name in LABELS:
        folder = (extra if name in EXTRA else base) / name
        info, ids, counts = load_run(folder)
        if (
            info["name"],
            info["epochs"],
            info["train"],
            info["val"],
            info["device"],
            info["threads"],
        ) != (name, 10, 714, 100, "cpu", 4):
            raise ValueError(f"Experimental setting mismatch at {folder}")
        losses[name] = verify(folder, info)
        signature = (ids, counts[:, 2].tolist())
        tp, pred, truth = counts[idx].sum(1).T
        f1 = 200 * tp / np.maximum(1, pred + truth)
        if name == "original":
            reference = signature
            original = f1
            score = info["f1"]
        if signature != reference:
            raise ValueError(f"Validation set mismatch at {folder}")
        low, high = np.percentile(f1 - original, [2.5, 97.5])
        rows.append(
            {
                **info,
                "delta_pp": 100 * (info["f1"] - score),
                "low_pp": low,
                "high_pp": high,
            }
        )
    rows.sort(key=lambda x: -x["f1"])
    with (extra / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (extra / "epoch_loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *LABELS])
        for i in range(10):
            writer.writerow([i + 1, *[round(losses[n][i], 6) for n in LABELS]])
    lines = [
        "# Inoob 手写分割实验，九个模型的第 10 轮表现",
        "",
        "全部使用 CPU，从零训练。每轮对 714 张图各采一个 128 × 128 图块，批量 2，每个模型共更新 3,570 次。固定种子 123，验证用相同的 100 张原尺寸图片，预测概率阈值为 0.5，按像素汇总。表中精确率、召回率、F1 和 IoU 的单位为 %。",
        "",
        "|模型|参数量|精确率|召回率|F1|IoU|训练分钟|训练峰值 MiB|验证秒/张|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        pct = "|".join(
            f"{100 * r[k]:.2f}" for k in ("precision", "recall", "f1", "iou")
        )
        lines.append(
            f"|{LABELS[r['name']]}|{r['params']:,}|{pct}|{r['train_seconds'] / 60:.2f}|{r['train_peak_mib']:.1f}|{r['eval_seconds'] / 100:.3f}|"
        )
    lines.extend(
        [
            "",
            "## 新增模型相对项目原骨干的 F1 差值",
            "",
            "按验证页配对重采样 5,000 次。95% 区间仅反映验证页抽样波动，不包含训练随机性，也没有校正多重比较。正值表示新增模型的 F1 更高。",
            "",
            "|新增模型|差值（百分点）|95% 区间（百分点）|",
            "|---|---:|---:|",
        ]
    )
    for r in rows:
        if r["name"] in EXTRA:
            lines.append(
                f"|{LABELS[r['name']]}|{r['delta_pp']:+.2f}|[{r['low_pp']:+.2f}, {r['high_pp']:+.2f}]|"
            )
    lines.extend(
        [
            "",
            "## 适用范围",
            "",
            "比较对象是 RGB 输入、单通道输出的分割网络。原骨干为适配后的网络，不含原项目的颜色筛选、连通域处理或纸面修复。没有使用独立测试集。",
            "",
            "训练采用 Adam，U-Net 学习率为 0.0001，其余为 0.001。统一使用正类权重为 4 的二元交叉熵和 Dice 损失。各进程用 4 个 CPU 线程，部分运行时间重叠。训练峰值为进程当时的历史峰值常驻内存，验证计时不含读盘。",
            "",
            "前五个模型沿用上一批结果。新增模型的实现与复现方法见[实验说明](../../docs/EXTRA_BASELINES.md)。",
        ]
    )
    (extra / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/inoob10"))
    p.add_argument("--extra", type=Path, default=Path("runs/extra10"))
    a = p.parse_args()
    combine(a.base, a.extra)
