"""Run InkSep on validation sample 773 using the local CPU checkpoint."""
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training import baselines
from bench_cpu import inputs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/Inoob/val"
MODEL = ROOT / "models/inksep-10.pt"
OUT = ROOT / "runs/inksep-materials/demo/773"


def process(bgr, threshold=0.5):
    h, w = bgr.shape[:2]
    net = baselines.model("original").to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    net.eval()
    start = perf_counter()
    with torch.inference_mode():
        x = inputs(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])
        x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="reflect")
        pred = net(x)[0, 0, :h, :w].numpy() >= np.log(threshold / (1 - threshold))
    elapsed = perf_counter() - start
    mask = pred.astype(np.uint8) * 255
    result = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    result[~pred] = bgr[~pred]
    return mask, result, elapsed


def main():
    parser = argparse.ArgumentParser(description="InkSep 第 773 号样本现场推理")
    parser.add_argument("--no-open", action="store_true", help="保存图片后不打开预览")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    print("InkSep  |  CPU  |  Inoob 验证样本 773", flush=True)
    path = DATA / "im/dehw_train_00773.jpg"
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    print(f"[1/4] 读取原图  {path.name}  ({w} × {h})", flush=True)
    print("[2/4] 加载第 10 轮权重并预测手写区域……", flush=True)
    mask, result, elapsed = process(bgr)
    pred = mask > 0
    print(f"[3/4] 预测到 {pred.sum():,} 个手写像素，推理耗时 {elapsed:.3f} 秒", flush=True)
    print("[4/4] 已完成局部修复，正在保存对比图……", flush=True)
    # Ground truth is used only for scoring after the result has been generated.
    gt = cv2.imread(str(DATA / "gt/dehw_train_00773.png"), cv2.IMREAD_GRAYSCALE)
    if gt is not None and gt.shape == pred.shape:
        truth = gt > 127
        f1 = 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
        print(f"本页手写分割 F1  {f1:.2%}    判定阈值  0.50")
    panel = np.full((h + 96, w * 2 + 48, 3), (66, 47, 16), np.uint8)
    for left, label, img in [(16, "773   /   Original", bgr), (w + 32, "InkSep   /   Result", result)]:
        panel[80:-16, left:left+w] = img
        cv2.putText(panel, label, (left + 8, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (246, 249, 244), 2, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, img in [("mask.png", mask), ("result.png", result), ("comparison.png", panel)]:
        if not cv2.imwrite(str(OUT / name), img):
            raise OSError(OUT / name)
    print(f"已保存到 {OUT.relative_to(ROOT)}/", flush=True)
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(OUT / "comparison.png")], check=True)


if __name__ == "__main__":
    main()
