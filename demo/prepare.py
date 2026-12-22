"""Fetch pinned public sample images once, then reproduce the local review."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from erase import erase, read_image

base = "https://raw.githubusercontent.com/xiao-baia/HandWritingRemove/db022d8b0be66a2de2f39d614f8db8b56e935805/images/"
for item in json.loads((root / "results.json").read_text()):
    folder = root / item["id"]
    folder.mkdir(exist_ok=True)
    src = folder / "input.jpg"
    name = item["file"]
    print(name, flush=True)
    if not src.exists():
        raw = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "120", base + name]
        )
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected file: {name}")
        src.write_bytes(raw)
    if hashlib.sha256(src.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Unexpected file: {src}")
    if (folder / "info.json").exists() and all(
        (folder / file).exists()
        for file in ("before.jpg", "after.jpg", "output.png", "mask.png")
    ):
        continue
    start = time.perf_counter()
    a = read_image(src, "RGB")
    b, m = erase(a)
    Image.fromarray(b).save(folder / "output.png")
    Image.fromarray(m).save(folder / "mask.png")
    item["seconds"] = round(time.perf_counter() - start, 2)
    item["area"] = round(100 * (m > 0).mean(), 2)
    for arr, key in [(a, "before"), (b, "after")]:
        im = Image.fromarray(arr)
        im.thumbnail((1250, 1750))
        im.save(folder / (key + ".jpg"), quality=92)
    (folder / "info.json").write_text(json.dumps(item, ensure_ascii=False, indent=2))

subprocess.run([sys.executable, str(root / "build.py")], check=True)
