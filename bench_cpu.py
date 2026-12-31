"""Reproducible CPU comparison using the paired Inoob im/gt splits."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training import baselines
from training import extra_models


def pairs(root, split):
    d = root / split
    a = {f.stem: f for f in (d / "im").glob("*.jpg")}
    b = {f.stem: f for f in (d / "gt").glob("*.png")}
    if not a or a.keys() != b.keys():
        raise ValueError(f"Unmatched or missing pairs in {d}")
    return [(a[k], b[k]) for k in sorted(a)]


def read(pair):
    x = cv2.cvtColor(cv2.imread(str(pair[0])), cv2.COLOR_BGR2RGB)
    y = cv2.imread(str(pair[1]), 0) > 127
    if x.shape[:2] != y.shape:
        raise ValueError(pair)
    return x, y


def crop(pair, rng):
    x, y = read(pair)
    h, w = y.shape
    for _ in range(10):
        i, j = rng.integers([h - 127, w - 127])
        t = y[i : i + 128, j : j + 128]
        if t.sum() >= 64:
            break
    return x[i : i + 128, j : j + 128], t


def inputs(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255)


def objective(pred, t):
    bce = F.binary_cross_entropy_with_logits(pred, t, pos_weight=pred.new_tensor(4.0))
    p = pred.sigmoid()
    return bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)


def fit(net, train, lr, epochs, out):
    rng = np.random.default_rng(123)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.perf_counter()
    net.train()
    if len(train) % 2:
        raise ValueError("Batch size 2 requires an even training set")
    with (out / "loss.csv").open("w") as log:
        print("step,loss,seconds", file=log)
        for epoch in range(epochs):
            batch_losses = []
            order = rng.permutation(len(train))
            for i in range(0, len(train), 2):
                x, y = zip(*(crop(train[k], rng) for k in order[i : i + 2]))
                x = inputs(np.stack(x))
                t = torch.from_numpy(np.stack(y)).unsqueeze(1).float()
                opt.zero_grad(set_to_none=True)
                pred = net(x)
                loss = objective(pred, t)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                batch_losses.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                step = (epoch * len(train) + i) // 2 + 1
                elapsed = time.perf_counter() - t0
                print(step, loss.item(), elapsed, sep=",", file=log)
                if step % 50 == 0 or i == len(train) - 2:
                    log.flush()
                    print(step, round(loss.item(), 4), round(elapsed, 2), flush=True)
            if epochs > 1:
                path = out / f"epoch-{epoch + 1:02d}.pt"
                tmp = path.with_suffix(".tmp")
                torch.save(net.state_dict(), tmp)
                tmp.replace(path)
                print(
                    f"epoch={epoch + 1} mean_loss={np.mean(batch_losses):.6f} seconds={elapsed:.1f}",
                    flush=True,
                )
    torch.save(net.state_dict(), out / "model.pt")
    return elapsed


def peak_mb():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def metrics(tp, pred, truth):
    return {
        "precision": tp / max(1, pred),
        "recall": tp / max(1, truth),
        "f1": 2 * tp / max(1, pred + truth),
        "iou": tp / max(1, pred + truth - tp),
    }


@torch.inference_mode()
def evaluate(net, val, out):
    net.eval()
    tp = pred = truth = 0
    elapsed = 0.0
    with (out / "pages.csv").open("w") as log:
        print("stem,tp,pred,truth,seconds", file=log)
        for n, pair in enumerate(val, 1):
            x, y = read(pair)
            h, w = y.shape
            start = time.perf_counter()
            image = inputs(x[None])
            image = F.pad(image, (0, (-w) % 32, 0, (-h) % 32), mode="reflect")
            mask = net(image)[0, 0, :h, :w].numpy() >= 0
            dt = time.perf_counter() - start
            elapsed += dt
            counts = int((mask & y).sum()), int(mask.sum()), int(y.sum())
            print(pair[0].stem, *counts, dt, sep=",", file=log)
            tp += counts[0]
            pred += counts[1]
            truth += counts[2]
            if n % 20 == 0:
                log.flush()
                print("val", n, round(elapsed, 2), flush=True)
    return dict(
        **metrics(tp, pred, truth), tp=tp, pred=pred, truth=truth, eval_seconds=elapsed
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "name",
        choices=[*extra_models.NAMES, "unet", "enet", "fastscnn", "ours", "original"],
    )
    p.add_argument("--root", type=Path, default=Path("data/Inoob"))
    p.add_argument("--out", type=Path, default=Path("runs/inoob"))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(123)
    net = baselines.model(args.name).cpu().to(memory_format=torch.channels_last)
    train, val = pairs(args.root, "train"), pairs(args.root, "val")
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=False)
    lr = args.lr or (1e-4 if args.name == "unet" else 1e-3)
    info = {
        "name": args.name,
        "params": sum(p.numel() for p in net.parameters()),
        "train": len(train),
        "val": len(val),
        "lr": lr,
        "epochs": args.epochs,
        "threads": args.threads,
        "device": "cpu",
        "torch": str(torch.__version__),
    }
    print(info, flush=True)
    info["train_seconds"] = fit(net, train, lr, args.epochs, out)
    info["train_peak_mib"] = peak_mb()
    (out / "train.json").write_text(json.dumps(info, indent=2))
    info.update(evaluate(net, val, out))
    info["peak_mib"] = peak_mb()
    (out / "metrics.json").write_text(json.dumps(info, indent=2))
    print(info)
