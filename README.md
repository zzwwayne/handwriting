# InkSep · 文档手写去除

InkSep 在本地 CPU 上识别文档中的手写笔迹，再用周围的纸面像素修补选中区域。网页支持上传图片、调整判定阈值、拖动对比原图和修复结果，以及下载 PNG。

[快速启动](#快速启动) · [复现 773 号样本](#复现-773-号样本) · [九模型实验报告](reports/extra10/report.md) · [ONNX 离线工具](docs/ONNX.md)

## 快速启动

使用 Python 3.12，在仓库根目录执行以下命令。网页使用随仓库提供的 [InkSep 第 10 轮权重](models/inksep-10.pt)，无需重训。

```sh
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt
.venv-train/bin/python inksep_web.py
```

macOS 完成安装后也可以双击 `启动InkSep.command`。浏览器打开 [本地页面](http://127.0.0.1:8773/)，选择图片，点击「开始去手写」。可以拖动分界线、检查预测掩膜和下载修复结果。服务仅监听本机，按 Ctrl+C 停止。上传支持 JPG 或 PNG，最大 12 MB、400 万像素。

## 复现 773 号样本

网页默认使用内置模拟文档。如果要复现 773 号样本，请从 [Inoob 数据集](https://huggingface.co/datasets/Inoob/HandwritingSegmentationDataset) 获取 val.zip，解压到 `data/Inoob/val/`，确保以下两个文件存在后重启服务。

- `im/dehw_train_00773.jpg`
- `gt/dehw_train_00773.png`

运行 `.venv-train/bin/python demo773.py --no-open` 可生成该样本的掩膜、修复图和对比图，保存在 `runs/inksep-materials/demo/773/`。模型逐像素预测手写概率，OpenCV Telea 修复选中区域。标注仅用于计算分割指标。阈值 0.50 时，773 号单页 F1 为 93.68%，全部 100 张验证图汇总 F1 为 69.85%。这两个数衡量定位效果，修复后仍需核对原文。

## CPU 训练与评测

InkSep 在 714 张训练图上训练 10 轮。下表按 100 张验证图的全部像素汇总，采用 0.50 的手写判定阈值。

| 参数量 | 精确率 | 召回率 | F1 | IoU | 本机训练耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 57,441 | 56.61% | 91.16% | 69.85% | 53.67% | 约 2 分 26 秒 |

[完整指标与耗时](reports/extra10/summary.csv) · [逐轮损失](reports/extra10/epoch_loss.csv) · [阈值实验](reports/thresholds.csv)

按 [数据与环境说明](docs/CPU_BASELINES.md) 准备训练集和验证集。运行以下命令复现网页模型训练。完整对比见 [扩展实验说明](docs/EXTRA_BASELINES.md)。

```sh
.venv-train/bin/python bench_cpu.py original --epochs 10 --out runs/inoob10
```

训练结果写入 `runs/inoob10/original/`，不会覆盖网页权重。若目录已有实验记录，请更换输出路径。

## 项目结构

| 入口或目录 | 用途 |
| --- | --- |
| [inksep_web.py](inksep_web.py) · [demo/](demo/) | 网页服务、前端和离线对比工具 |
| [demo773.py](demo773.py) · [erase.py](erase.py) | 单页推理和 ONNX 命令行工具 |
| [models/](models/) · [examples/](examples/) | 模型权重、模拟文档与示例输出 |
| [bench_cpu.py](bench_cpu.py) · [training/](training/) | CPU 训练入口、网络结构与评测脚本 |
| [docs/](docs/) · [reports/](reports/) | 使用说明、实验方法与结果表 |
| [tests/](tests/) | 在仓库根目录运行 `.venv-train/bin/python -m unittest -v` |

本地数据集放在 `data/`，训练输出和演示结果写入 `runs/`。这两个目录均不提交到 Git。
