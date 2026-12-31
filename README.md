# InkSep · 文档手写去除

[项目仓库](https://github.com/zzwwayne/handwriting) · [九模型实验报告](reports/extra10/report.md) · [训练耗时与验证指标](reports/extra10/summary.csv) · [阈值实验](reports/thresholds.csv)

## 本地网页演示

使用 Python 3.12，在仓库根目录执行以下命令。网页使用随仓库提供的 [InkSep 第 10 轮权重](models/inksep-10.pt)，无需重训。

```sh
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt
.venv-train/bin/python inksep_web.py
```

macOS 完成安装后也可以双击 `启动InkSep.command`。浏览器打开 [本地页面](http://127.0.0.1:8773/)，选择图片，点击「开始去手写」。可以拖动分界线、检查预测掩膜和下载修复结果。服务仅监听本机，按 Ctrl+C 停止。上传支持 JPG 或 PNG，最大 12 MB、400 万像素。

网页默认使用内置模拟文档。如果要复现 773 号样本，请从 [Inoob 数据集](https://huggingface.co/datasets/Inoob/HandwritingSegmentationDataset) 获取 val.zip，解压到 `data/Inoob/val/`，确保以下两个文件存在后重启服务。

- `im/dehw_train_00773.jpg`
- `gt/dehw_train_00773.png`

运行 `.venv-train/bin/python demo773.py --no-open` 可生成该样本的掩膜、修复图和对比图，保存在 `runs/inksep-materials/demo/773/`。模型逐像素预测手写概率，OpenCV Telea 修复选中区域。标注仅用于计算分割指标。阈值 0.50 时，773 号单页 F1 为 93.68%，全部 100 张验证图汇总 F1 为 69.85%。这两个数衡量定位效果，修复后仍需核对原文。

## CPU 训练与评测

按 [数据与环境说明](CPU_BASELINES.md) 准备训练集和验证集。运行以下命令复现网页模型训练。完整对比见 [扩展实验说明](EXTRA_BASELINES.md)。

```sh
.venv-train/bin/python bench_cpu.py original --epochs 10 --out runs/inoob10
```

训练结果写入 `runs/inoob10/original/`，不会覆盖网页权重。若目录已有实验记录，请更换输出路径。

## ONNX 离线工具

安装下方依赖后，在 Mac 双击 **去手写.command**，选择 JPEG 或 PNG。结果自动打开，文件保存在原图旁，名称加上「_去手写」。如有同名结果，自动增加编号。原图保留。建议先试 [模拟试卷](examples/input.png)，对照 [处理结果](examples/output.png) 和 [修改范围](examples/mask.png)。

[10 张真实试卷的测试结果](demo/results.json) · [本地重建离线对比页面](demo/README.md)

## 命令行

进入本目录运行以下命令。

```sh
.venv/bin/python erase.py -i examples/input.png -o result.png --mask mask.png
.venv/bin/python erase.py --input "试卷.jpg" --output "去手写.png"
```

输入上限 2400 万像素。自动校正 EXIF 方向，透明底按白色合成，输出正向 RGB PNG。命令行会覆盖已存在的结果文件，禁止输出与原图同路径。

| 选项 | 用法 |
| --- | --- |
| --mode auto | 默认。尝试识别黑灰色笔迹，同时去除红蓝色 |
| --mode color | 仅按颜色去红蓝标记，适合黑白印刷卷上只需去批改的情况 |
| --threshold 0.8 | 提高黑灰笔迹判定阈值，减少误擦。默认 0.65，取值在 0 到 1 之间，不影响红蓝色 |
| --mask mask.png | 白色表示交给修复算法的范围 |
| --protect keep.png | 与正向图片尺寸一致的灰度图。非零区域保留，纯黑区域允许修改 |

## 适用范围

此处的 ONNX 模型仅用合成数据训练。适合先试白底、正向、清晰的练习纸。自动模式通过双尺度小型 U-Net、连通笔画筛选、颜色规则和 OpenCV 局部修复生成图片。红蓝色印刷字、印章也可能被清除。大号标题、插图、倾斜页面可能误擦，浅铅笔、压住印刷字的笔迹和密集答案可能残留。请对照原件核对数字与公式，没有真实试卷准确率结论。

## 环境与验证

本机使用 Python 3.13。换电脑时可在项目目录创建新环境，首次安装依赖需要软件包来源。推理只使用随项目提供的 models/eraser.onnx 和本地 CPU，无联网、上传或在线下载步骤。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
```

example.py 使用 macOS 字体重建合成样例。可选训练脚本 train.py 另需 torch、onnx、onnxscript 及 macOS 字体。在本目录运行 .venv/bin/python train.py 训练 1500 步，再运行 .venv/bin/python train.py models/step1500.pt 导出并覆盖 ONNX。日常使用无需训练。

[原始设计方案](DESIGN.md) 记录长期规划，与当前试用版能力有区别。
