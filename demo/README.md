# 10 张试卷实测

仓库保留实测记录和对比工具。原图和包含个人信息的预览仅在本机生成。安装项目依赖后，在项目根目录运行以下命令，首次通过 curl 下载 10 张指定版本的公开图片并校验 SHA-256。后续运行复用现有结果。

```sh
.venv/bin/python demo/prepare.py
```

双击 demo/index.html，可单独复制此文件到另一台电脑。左右方向键切换，点击图片放大，拖动同步移动，Esc 复位。页面内嵌缩略预览，展示预先计算的模型结果。只有主动点击来源链接才需要网络。

建议从 03 下半页开始，展示大段黑笔算式减少，再看 05 的浅铅笔和插图，最后用 09 说明方格中文的局限。10 张都有残留或误擦，不能据此承诺无损清除。02 等页眉存在手写个人信息，公开演示前请确认素材权限并遮挡个人信息。原始实测文件未打码。

全部图片来自 [xiao-baia/HandWritingRemove 示例目录](https://github.com/xiao-baia/HandWritingRemove/tree/db022d8b0be66a2de2f39d614f8db8b56e935805/images)。仓库附 Apache 2.0 许可，副本见 SOURCE-LICENSE.txt。单图原始链接、尺寸和处理数据见 results.json。图像内容的独立授权情况未核实。仅使用了该仓库的图片。

每个编号目录内，input.jpg 为下载原件，output.png 为本机处理结果，mask.png 为修复范围。before.jpg 和 after.jpg 为等比例缩小的演示预览。没有人工修补。单张耗时包括 EXIF 校正解码、auto 模式推理、局部修复和写出结果及蒙版，不含下载、预览生成和 Python 启动。每张只测一次，样本来自同一仓库，没有成对干净底图，无法据此计算准确率。

从项目根目录复跑一张可用以下命令。build.py 仅根据已保存的预览与统计重建页面，并校验全尺寸输出在修复范围以外的像素。

```sh
.venv/bin/python erase.py -i demo/03/input.jpg -o result.png --mask mask.png --mode auto --threshold 0.65
```

模型 models/eraser.onnx 的 SHA-256 为 d08c6ea30e2abb538ca3330e7d0ce357e76d2ae18fc5019d2658189a75b1db6c。
