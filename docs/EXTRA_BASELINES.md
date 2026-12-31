# CPU 手写分割扩展实验

[九模型对照报告](../reports/extra10/report.md) 和 [逐轮平均训练损失](../reports/extra10/epoch_loss.csv) 由 compare_extended.py 生成。上轮五个模型的原始记录保留在 runs/inoob10，新增四个模型单独保存在 runs/extra10。仓库附带演示权重与汇总结果，不含数据集和下载的参考代码。

## 网络与适配

使用参考实现的默认主干宽度。四个模型均从零训练，未使用外部权重或论文各自的训练日程。各网络在相同数据和预算下进行单通道二分类，评价对象是手写蒙版。不能将这些分数直接当作对原论文的复现结果。

|网络|实现来源|适配方式|
|---|---|---|
|ESPNet|[sacmehta/ESPNet](https://github.com/sacmehta/ESPNet/blob/master/train/Model.py)|p=2、q=8。五路空洞卷积分支需要多个通道，保留原有 20 通道解码器，末端加 1×1 卷积映射到一个通道。将与 PyTorch 同名方法冲突的列表改名。|
|LEDNet|[xiaoyufenfei/LEDNet](https://github.com/xiaoyufenfei/LEDNet/blob/master/train/lednet.py)|沿用公开 PyTorch 实现的编码器和注意力金字塔，移除仅用于预训练的编码头。解码器输出两类得分，用前景减背景得到二分类 logit，按输入尺寸插值。|
|MALUNet|[JCruan519/MALUNet](https://github.com/JCruan519/MALUNet)|保留空间和通道注意力桥，末端 Sigmoid 交由统一损失处理。|
|EGE-UNet|[JCruan519/EGE-UNet](https://github.com/JCruan519/EGE-UNet)|保留多轴注意力、分组聚合桥、引导分支。仅对最终输出计算损失，不额外叠加辅助监督损失。|

MALUNet 与 EGE-UNet 的初始化调用 PyTorch 内置 trunc_normal_，移除未使用的 einops 导入。prepare_references.py 记录四份原始文件的 Git blob 标识，核验后再准备适配代码。若上游已更新，请核对版本，避免用不同代码解读已有权重。

## 运行

使用与[首批实验](CPU_BASELINES.md)相同的训练环境和 Inoob 目录。首次准备网络源码需要访问 GitHub，训练与验证不联网。重跑时指定新输出路径以免覆盖。以下为顺序运行示例，本机记录使用两个并行进程，各 4 个线程。

```sh
.venv-train/bin/python -m training.prepare_references
.venv-train/bin/python -m unittest -q
# 如果已有五个模型的十轮结果，可跳过第一个循环。
for name in unet enet fastscnn original ours; do
  .venv-train/bin/python bench_cpu.py "$name" --epochs 10 --out runs/inoob10
done
for name in egeunet malunet espnet lednet; do
  .venv-train/bin/python bench_cpu.py "$name" --epochs 10 --out runs/extra-repeat
done
.venv-train/bin/python -m training.compare_extended --base runs/inoob10 --extra runs/extra-repeat
```

每个网络的 model.pt 是末轮权重，需用 baselines.model 创建同名结构加载。它们不兼容原项目直接调用的双通道 ONNX。汇总时检查 10 个权重文件、3,570 步损失，以及末轮权重可加载性。各实验要求相同的验证图标识和手写像素计数，不按分数筛选模型。
