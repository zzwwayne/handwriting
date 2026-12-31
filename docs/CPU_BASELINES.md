# 手写蒙版 CPU 对照

[本机实验报告](../reports/inoob/report.md) 和 [指标表](../reports/inoob/summary.csv) 由脚本生成，仓库仅保留汇总结果。下列为首次短训的记录。

| 网络 | 参数量 | F1 | IoU | 训练耗时 |
|---|---:|---:|---:|---:|
| 项目原骨干，RGB 单输出 | 57,441 | 48.11% | 31.67% | 14.8 秒 |
| 局部细化与通道注意力 | 57,829 | 54.46% | 37.42% | 24.3 秒 |
| ENet | 359,216 | 47.40% | 31.07% | 18.5 秒 |
| Fast-SCNN | 1,135,473 | 44.01% | 28.22% | 131.4 秒 |
| U-Net | 31,031,745 | 43.32% | 27.65% | 167.7 秒 |

重训版均用 RGB 和单通道手写标签。之前原项目 auto 在相同验证集上 F1 为 57.27%，含原 ONNX、颜色规则、双尺度和连通域筛选。当前短训结果尚不足以支持替换原系统。改进版较同条件原骨干精确率提高，召回下降。原骨干与改进版共用数据序列和种子，但新增模块改变了部分层的随机初始化。单次结果无法归因到具体模块。

## 复现

使用 [Inoob](https://huggingface.co/datasets/Inoob/HandwritingSegmentationDataset) 的 train.zip 和 val.zip，按 data/Inoob/{train,val}/{im,gt} 解压。程序按同名 JPG / PNG 配对，不能使用仅有空白卷的目录。推荐 Python 3.12。以下命令创建新的输出目录，已存在的单模型目录不会被覆盖。

```sh
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt
for name in unet enet fastscnn original ours; do
  .venv-train/bin/python bench_cpu.py "$name" --out runs/repeat --epochs 1
done
.venv-train/bin/python -m training.compare_cpu runs/repeat
```

每轮按相同随机顺序在每页抽一个 128×128 图块，最多重采 10 次以找到至少 64 个手写像素。种子 123，批量 2，357 次更新。Adam，U-Net 学习率 0.0001，其余 0.001，正类权重 4 的二元交叉熵加 Dice 损失。未引入印刷伪标签。预测阈值 0.5，人工分割目标以文件灰度大于 127 为准。先在右侧和底部反射补齐至 32 的倍数，再裁回整页。逐图原始计数见 pages.csv。训练峰值指进程常驻内存历史峰值。全页验证 U-Net 的进程峰值约 17.4 GiB，内存紧张时注意分开运行。

## 结构依据

依据 [U-Net](https://arxiv.org/abs/1505.04597)、[ENet](https://arxiv.org/abs/1606.02147)、[Fast-SCNN](https://arxiv.org/abs/1902.04502) 在 PyTorch 实现标准宽度主干，统一为单通道二分类头。U-Net 使用不补边卷积、中心裁剪和镜像边界。ENet 保留非对称卷积、扩张卷积和最大反池化。Fast-SCNN 使用双分支特征融合和金字塔池化。这里采用统一的短训方案，没有复现各论文的训练日程。模型权重保存在各自的 model.pt，不能直接传给原双通道 ONNX 推理脚本。
