"""Generate a synthetic test page with known answers and a clean reference."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

folder = Path("examples")
folder.mkdir(exist_ok=True)
im = Image.new("RGB", (850, 540), (252, 251, 247))
d = ImageDraw.Draw(im)


def label(x, y, t, size=24):
    font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/"
        + (
            "Times New Roman.ttf"
            if t.isascii() or "÷" in t or "−" in t or "×" in t
            else "Songti.ttc"
        ),
        size,
    )
    d.text((x, y), t, font=font, fill="#202328")


label(50, 30, "数学练习卷    /    四则运算", 33)
d.line((50, 93, 790, 93), fill="#303030", width=2)
label(50, 116, "一、计算下列各题。")
label(65, 188, "1.   18 + 24 =")
label(480, 188, "2.   63 ÷ 7 =")
label(65, 278, "3.   15 × 3 =")
label(480, 278, "4.   96 − 42 =")
label(50, 365, "二、一本书共 120 页，已经读了 75 页，还剩多少页？")
label(65, 450, "答：还剩                         页。")
d.line((185, 485, 342, 485), fill="black", width=1)
im.save(folder / "clean.png")


def stroke(x, y, pts, c="#25252a", width=3):
    d.line([(x + a, y + b) for a, b in pts], fill=c, width=width, joint="curve")


def four(x, y, c):
    stroke(x, y, [(15, 0), (1, 24), (26, 22)], c)
    stroke(x, y, [(20, 6), (17, 38)], c)


def five(x, y, c):
    stroke(
        x,
        y,
        [
            (25, 0),
            (5, 3),
            (2, 18),
            (12, 14),
            (20, 16),
            (23, 24),
            (19, 33),
            (10, 37),
            (0, 33),
        ],
        c,
    )


four(228, 181, "#25252a")
stroke(
    265, 181, [(0, 10), (5, 3), (14, 0), (21, 4), (21, 10), (17, 18), (1, 35), (25, 32)]
)
stroke(
    645,
    181,
    [(18, 14), (9, 20), (2, 18), (1, 10), (5, 2), (13, 0), (19, 4), (17, 18), (10, 37)],
    "#203ea3",
)
four(226, 273, "#696969")
five(258, 273, "#696969")
five(636, 271, "#222222")
four(670, 271, "#222222")
four(228, 438, "#243a95")
five(260, 438, "#243a95")
for x, y in [(352, 170), (718, 265), (420, 434)]:
    stroke(x, y, [(0, 23), (12, 36), (29, 16), (48, 0)], "#cd2935", 4)
im.save(folder / "input.png")
