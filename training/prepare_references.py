"""Prepare local research dependencies. Verify upstream blob IDs before import."""

import hashlib
import urllib.request
from pathlib import Path

SOURCES = [
    [
        "esp",
        "sacmehta/ESPNet",
        "train/Model.py",
        "486a4245092be209822b41b41f21e4662f73633f",
    ],
    [
        "led2",
        "xiaoyufenfei/LEDNet",
        "train/lednet.py",
        "b247d45b0d27513173db1e586446e75b03f7d5d0",
    ],
    [
        "mal",
        "JCruan519/MALUNet",
        "models/malunet.py",
        "609522f80cb985305d3384f83123d481dbde4094",
    ],
    [
        "ege",
        "JCruan519/EGE-UNet",
        "models/egeunet.py",
        "493be223cd48b0f9d2ac6daeb099db307e8ad470",
    ],
]
ROOT = Path(__file__).resolve().parents[1] / "data" / "references"


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, repo, path, sha in SOURCES:
        raw = ROOT / f"{key}.src"
        if not raw.exists():
            with urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{repo}/HEAD/{path}", timeout=40
            ) as r:
                raw.write_bytes(r.read())
        data = raw.read_bytes()
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != sha:
            raise ValueError(
                f"Review changed upstream source {repo}/{path} {digest} before using it"
            )
        s = data.decode().replace("\r\n", "\n")
        s = s.replace("from einops import rearrange", "").replace(
            "from timm.models.layers import trunc_normal_",
            "from torch.nn.init import trunc_normal_",
        )
        s = s.replace("self.modules", "self.stages").replace(
            "torch.sigmoid(out0)", "out0"
        )
        (ROOT / f"{key}.py").write_text(
            f"# Adapted from https://github.com/{repo} {path} blob {sha}\n" + s
        )


if __name__ == "__main__":
    prepare()
