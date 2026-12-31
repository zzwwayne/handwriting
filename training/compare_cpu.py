"""Validate per-page counts and summarize a completed Inoob benchmark."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bench_cpu import metrics

NAMES = {
    "original": "项目原骨干",
    "ours": "局部细化＋通道注意力",
    "enet": "ENet",
    "fastscnn": "Fast-SCNN",
    "unet": "U-Net",
}


def load_run(folder):
    with (folder / "pages.csv").open() as f:
        rows = list(csv.DictReader(f))
    info = json.loads((folder / "metrics.json").read_text())
    ids = [p["stem"] for p in rows]
    counts = np.array([[int(r[k]) for k in ("tp", "pred", "truth")] for r in rows])
    assert len(ids) == len(set(ids)) == info["val"]
    assert np.all(counts >= 0) and (counts[:, 0, None] <= counts[:, 1:]).all()
    totals = counts.sum(0).tolist()
    assert totals == [info[k] for k in ("tp", "pred", "truth")]
    for k, v in metrics(*totals).items():
        assert abs(v - info[k]) < 1e-8
    return info, ids, counts


def summarize(root):
    all_counts = {}
    rows = []
    reference = None
    for name in NAMES:
        info, ids, counts = load_run(root / name)
        signature = (ids, counts[:, 2].tolist(), info["train"], info["epochs"])
        if reference is None:
            reference = signature
        if reference != signature or info["name"] != name:
            raise ValueError(f"Mismatched run: {name}")
        rows.append(info)
        all_counts[name] = counts
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Resample pages, not pixels. This does not quantify seed-to-seed variation.
    indices = np.random.default_rng(413).integers(0, len(ids), (5000, len(ids)))

    def f1(name):
        tp, pred, truth = all_counts[name][indices].sum(1).T
        return 200 * tp / np.maximum(pred + truth, 1)

    low, high = np.percentile(f1("ours") - f1("original"), [2.5, 97.5])
    diff = 100 * (rows[1]["f1"] - rows[0]["f1"])
    lines = [
        "# Inoob 手写分割 CPU 对照实验",
        "",
        f"每个模型训练 {rows[0]['epochs']} 轮，训练图 {info['train']} 张，验证图 {info['val']} 张。按全体验证像素汇总，指标单位为 %。",
        "",
        "|网络|参数量|精确率|召回率|F1|IoU|训练秒数|训练峰值 MiB|验证秒/张|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda row: -row["f1"]):
        values = "|".join(
            f"{100 * r[k]:.2f}" for k in ("precision", "recall", "f1", "iou")
        )
        lines.append(
            f"|{NAMES[r['name']]}|{r['params']:,}|{values}|{r['train_seconds']:.1f}|{r['train_peak_mib']:.1f}|{r['eval_seconds'] / len(ids):.3f}|"
        )
    lines.extend(
        [
            "",
            f"局部细化＋通道注意力相对原骨干的 F1 差值为 {diff:+.2f} 个百分点。按页配对重采样 5,000 次所得的 95% 区间为 [{low:+.2f}, {high:+.2f}] 个百分点，仅反映验证页抽样波动，未包含随机初始化或训练波动。",
            "",
            "模型从零训练。每轮每图采一个 128 × 128 图块，按同一个随机序列优先采到手写区域。验证保留原图分辨率，预测概率阈值 0.5，标注灰度大于 127 视为手写。未使用颜色规则或修复后处理。",
            "",
            "每进程使用 4 个 CPU 线程，部分实验同时运行。训练峰值为训练结束时进程的历史峰值常驻内存。验证计时含张量转换、补边和预测，不含读盘。用时仅供本机参考。",
            "",
            "单次短训用于检查各架构在固定采样预算下的表现。没有独立测试集，分数不能代表最终收敛精度或纸面修复质量。",
        ]
    )
    report = "\n".join(lines) + "\n"
    (root / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs/inoob"))
    summarize(parser.parse_args().root)
