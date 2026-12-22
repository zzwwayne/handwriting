"""Rebuild the self-contained review page from the saved model outputs."""

import base64
import json
from pathlib import Path
import statistics
from PIL import Image
import numpy as np

root = Path(__file__).resolve().parent
notes = [
    ("语文阅读", "黑笔填空明显减少，但诗句、标题和下半页正文出现大范围缺字。"),
    ("数学单元测验", "红蓝圈画和右上角分数淡化。页首印刷标题受损，底部仍有黑笔圈画。"),
    (
        "数学脱式计算",
        "下半页大段黑笔算式被擦掉，部分横线、数字和左侧笔迹仍在。建议放大下半页。",
    ),
    ("竖式与应用题", "中部竖式答案减少，红色勾画仍隐约可见，右下角货车插图被误擦。"),
    ("铅笔应用题", "下半页铅笔作答大幅减少，表格主体保留。商店插图和部分题干受损。"),
    ("阅读与表格", "印刷正文大体保留，表格中的浅色手写和右侧批改线仍有残留。"),
    ("口算练习", "浅色数字大多保留，左下花形轮廓和蓝色标题反而受损。"),
    ("语文填空", "顶部红色批注部分消失，黑笔中文答案大多保留。"),
    ("看拼音写词语", "方格中的黑笔字几乎没有去除，个别笔画缺失，红色长勾仍在。"),
    (
        "单元综合练习",
        "下方三列竖式笔迹明显减少，页首标题、选择题和部分运算符也被误删。",
    ),
]
data = []
for num, (title, note) in enumerate(notes, 1):
    folder = root / f"{num:02}"
    item = json.loads((folder / "info.json").read_text())
    item.update(title=title, note=note)
    from PIL import ImageOps

    a = np.asarray(
        ImageOps.exif_transpose(Image.open(folder / "input.jpg")).convert("RGB")
    )
    b = np.asarray(Image.open(folder / "output.png"))
    m = np.asarray(Image.open(folder / "mask.png"))
    assert (
        a.shape == b.shape == (item["height"], item["width"], 3)
        and m.shape == a.shape[:2]
    )
    for y in range(0, len(m), 256):
        r = slice(y, y + 256)
        assert not ((a[r] != b[r]).any(2) & (m[r] == 0)).any()
    data.append(item)
print(
    "verified",
    len(data),
    "mean",
    statistics.mean(d["seconds"] for d in data),
    "median",
    statistics.median(d["seconds"] for d in data),
)
(root / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
for item in data:
    for key in ("before", "after"):
        item[key] = (
            "data:image/jpeg;base64,"
            + base64.b64encode(
                (root / item["id"] / (key + ".jpg")).read_bytes()
            ).decode()
        )
(root / "index.html").write_text(
    (root / "template.html")
    .read_text()
    .replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
)
