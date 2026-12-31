"""Local InkSep browser demo. Run with .venv-train/bin/python inksep_web.py."""
import base64
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from demo773 import DATA, ROOT, process

SAMPLE = DATA / "im/dehw_train_00773.jpg"
if not SAMPLE.exists():
    SAMPLE = ROOT / "examples/input.png"
LABEL = DATA / "gt/dehw_train_00773.png"
LOCK = threading.Lock()


def png(arr):
    ok, data = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("图片编码失败")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def predict(raw, threshold):
    if not 0.05 <= threshold <= 0.95:
        raise ValueError("阈值应在 0.05 到 0.95 之间")
    if raw:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > 4_000_000:
                raise ValueError("请选择 400 万像素以内的图片")
            rgba = ImageOps.exif_transpose(im).convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.getchannel("A"))
            x = cv2.cvtColor(np.asarray(bg), cv2.COLOR_RGB2BGR)
    else:
        x = cv2.imread(str(SAMPLE))
    mask, result, elapsed = process(x, threshold)
    f1 = None
    if not raw and SAMPLE.parent == DATA / "im" and LABEL.exists():
        gt = cv2.imread(str(LABEL), 0) > 127
        pred = mask > 0
        f1 = float(2 * (gt & pred).sum() / (gt.sum() + pred.sum()))
    return dict(result=png(result), mask=png(mask), f1=f1,
                pixels=cv2.countNonZero(mask), ms=round(elapsed * 1000))


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            page = (ROOT / "demo/inksep.html").read_text()
            if SAMPLE.parent != DATA / "im":
                page = page.replace('data-sample="773"', 'data-sample="example"')
            self.send_data(page.encode(), "text/html; charset=utf-8")
        elif self.path == "/773.jpg":
            self.send_data(SAMPLE.read_bytes(), "image/png" if SAMPLE.suffix == ".png" else "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/predict" or self.headers.get("Host") != self.server.address
                or urlsplit(self.headers.get("Origin", "")).netloc not in ("", self.server.address)
                or not self.headers.get("X-Threshold")):
            return self.send_error(403)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 <= n <= 12 * 1024 * 1024:
                raise ValueError("请选择 12 MB 以内的图片")
            with LOCK:
                payload = predict(self.rfile.read(n), float(self.headers["X-Threshold"]))
            self.send_data(json.dumps(payload).encode())
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            msg = str(exc) if isinstance(exc, ValueError) else "请检查图片格式、尺寸或本地模型文件"
            self.send_data(json.dumps(dict(error=msg)).encode(), status=400)
        except Exception:
            self.send_data(json.dumps(dict(error="推理失败，请检查模型和输入图片")).encode(), status=500)
            raise


if __name__ == "__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with ThreadingHTTPServer(("127.0.0.1", 8773), Handler) as server:
        server.address = "127.0.0.1:8773"
        url = "http://" + server.address + "/"
        print(f"InkSep  |  {url}  |  Ctrl+C 停止", flush=True)
        import sys
        if "--no-open" not in sys.argv:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
