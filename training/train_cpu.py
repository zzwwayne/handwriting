"""Train a small two-channel segmentation model on CPU."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from training.network import Net, objective


def warm_start(net, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(weights, strict=False)
    # Only entire new blocks may be absent, never silently omit backbone weights.
    allowed = {k for k in net.state_dict() if k.split(".")[0] in ("detail", "gate")
               and not any(w.startswith(k.split(".")[0] + ".") for w in weights)}
    if set(missing) != allowed or unexpected:
        raise ValueError(f"不兼容的权重 {missing=} {unexpected=}")


def export(net, path):
    import onnxruntime as ort
    net.eval()
    x = torch.rand(1, 1, 384, 384)
    torch.onnx.export(net, x, str(path), input_names=["ink"], output_names=["logits"],
                       opset_version=18, external_data=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    runtime = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    actual = runtime.run(None, {"ink": x.numpy()})[0]
    with torch.no_grad():
        expected = net(x).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-4)
    return float(np.abs(actual - expected).max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, help="SCUT-EnsExam root, omit for synthetic only")
    p.add_argument("--groups", type=Path, help="CSV with stem,group for template grouping")
    p.add_argument("--init", type=Path, help="state dict for fine-tuning")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--attention", action="store_true")
    p.add_argument("--protect", type=float, default=0., help="penalty on unchanged print")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lr", type=float)
    p.add_argument("--no-export", action="store_true")
    a = p.parse_args()
    if a.lr is None:
        a.lr = 0.0003 if a.init else 0.003
    if not (min(a.steps, a.batch, a.threads)>0 and 0<=a.seed<2**32
            and 0 < a.lr < float('inf') and 0 <= a.protect < float('inf')):
        p.error("Invalid steps, batch, threads, seed, learning rate or protection weight")
    if a.groups and not a.data:
        p.error("--groups requires --data")
    if a.out.exists():
        p.error("请使用新的输出目录，避免覆盖已有实验")
    if a.data:
        from training.ensexam import PatchSampler, split_pairs
        pairs = split_pairs(a.data, "train", a.groups)
        get_batch = PatchSampler(pairs, a.seed)
    else:
        from training.train import sample
        def get_batch(n):
            return np.stack([sample() for _ in range(n)])

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    net = Net(a.refine, a.attention).cpu().train()
    if a.init:
        warm_start(net, a.init)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    a.out.mkdir(parents=True)
    info = dict(vars(a), device="cpu", torch=str(torch.__version__),
                parameters=sum(p.numel() for p in net.parameters()),
                pages=len(pairs) if a.data else None)
    print(json.dumps(info, default=str), flush=True)
    (a.out/"config.json").write_text(json.dumps(info, default=str, indent=2))
    start = time.perf_counter()
    with (a.out/"loss.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["step", "loss", "elapsed_seconds"])
        for step in range(1, a.steps+1):
            data = torch.from_numpy(get_batch(a.batch))
            opt.zero_grad()
            loss = objective(net(data[:, :1]), data[:, 1:], a.protect)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"nonfinite loss at step {step}")
            loss.backward()
            opt.step()
            elapsed = time.perf_counter()-start
            writer.writerow([step, loss.item(), round(elapsed, 3)])
            if step % 100 == 0 or step == a.steps:
                log.flush()
                print(step, round(loss.item(),5), round(elapsed,2), flush=True)
            if step == 1000:
                opt.param_groups[0]["lr"] = a.lr/3
    torch.save(net.state_dict(), a.out/"weights.pt")
    if not a.no_export:
        print("ONNX max absolute error", export(net, a.out/"model.onnx"))


if __name__ == "__main__":
    main()
