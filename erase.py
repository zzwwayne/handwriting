"""Local document handwriting removal. No networking or model downloads."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL = Path(__file__).resolve().parent / "models" / "eraser.onnx"


def load_session(model=MODEL):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    return ort.InferenceSession(str(model), cfg, providers=["CPUExecutionProvider"])


def ink_map(gray):
    # Estimate local paper brightness before classifying ink.
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    return cv2.subtract(bg, gray)


def predict(gray, session=None):
    if session is None:
        session = load_session()
    ink = ink_map(gray).astype(np.float32) / 255
    h, w = ink.shape
    step, pad = 320, 32
    padded = np.pad(
        ink, ((pad, pad + (-h) % step), (pad, pad + (-w) % step)), mode="reflect"
    )
    scores = np.empty((2, h, w), np.float32)
    for y in range(0, h, step):
        for x in range(0, w, step):
            tile = padded[None, None, y : y + 384, x : x + 384].copy()
            logits = session.run(None, {"ink": tile})[0][0]
            region = scores[:, y : y + step, x : x + step]
            region[:] = logits[
                :, pad : pad + region.shape[1], pad : pad + region.shape[2]
            ]
    return 1 / (1 + np.exp(-np.clip(scores, -40, 40)))


def classify_strokes(gray, threshold, session=None):
    # Vote over whole strokes so the repair does not leave half a character.
    ink = (ink_map(gray) > 42).astype("uint8")
    count, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    if count == 1:
        return ink
    area = stats[:, cv2.CC_STAT_AREA]
    widths, heights = stats[:, 2], stats[:, 3]

    if session is None:
        session = load_session()

    def votes(image):
        hand, printed = predict(image, session)
        score = (hand + 1 - printed) * 0.5
        if image.shape != gray.shape:
            score = cv2.resize(score, gray.shape[::-1])
        return np.bincount(ids.ravel(), score.ravel(), minlength=count) / area.clip(1)

    score = votes(gray)
    # A larger view helps with fine, low-contrast handwriting. Require evidence
    # from the native view too, to limit false positives on large print.
    large = votes(cv2.resize(gray, None, fx=1.3, fy=1.3))
    combined = 0.35 * score + 0.65 * large
    keep = (combined >= threshold) & (score > 0.20) & (area >= 12)
    keep &= (heights >= 7) & (widths >= 4)
    # Isolated thin diagonal operators and punctuation often look handwritten.
    keep &= (area > 3.5 * np.maximum(widths, heights)) | (score > 0.92)
    keep[0] = False
    drawn = keep[ids].astype("uint8")
    expanded = cv2.dilate(drawn, np.ones((3, 3), np.uint8))
    expanded[(ink != 0) & (drawn == 0)] = 0
    return expanded


def erase(rgb, mode="auto", threshold=0.65, protect=None, *, session=None):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    red, green, blue = cv2.split(rgb)
    color = (cv2.subtract(red, cv2.max(green, blue)) > 35) | (
        cv2.subtract(blue, cv2.max(green, red)) > 30
    )
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(color.astype("uint8"), kernel)
    if mode == "auto":
        scale = min(1, 2400 / max(h, w))
        small = cv2.resize(
            gray,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        expanded = classify_strokes(small, threshold, session)
        mask |= cv2.resize(expanded, (w, h), interpolation=cv2.INTER_NEAREST)
        # Protect long printed rules, including those under coloured marks.
        dark = cv2.inRange(gray, 0, 135)
        dark[color] = 0
        length = max(30, round(max(h, w) * 0.04))
        for shape in [(1, length), (length, 1)]:
            lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
            mask[lines > 0] = 0
    if protect is not None:
        if protect.shape != gray.shape:
            raise ValueError("保护蒙版尺寸需要与正向原图一致")
        mask[protect > 0] = 0
    mask *= 255
    if not mask.any():
        return rgb.copy(), mask
    if np.count_nonzero(mask) > 0.35 * mask.size:
        raise ValueError("疑似擦除范围过大，请使用白底文档或添加保护蒙版")
    result = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
    result[mask == 0] = rgb[mask == 0]
    return result, mask


def read_image(path, mode):
    with Image.open(path) as im:
        if im.width * im.height > 24000000:
            raise ValueError("图片超过 2400 万像素，请先缩小")
        im = ImageOps.exif_transpose(im)
        if mode == "RGB" and (im.has_transparency_data or "A" in im.getbands()):
            rgba = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba)
        return np.asarray(im.convert(mode))


def main():
    parser = argparse.ArgumentParser(description="离线试卷去手写，输出 PNG")
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("auto", "color"), default="auto")
    parser.add_argument(
        "--threshold", type=float, default=0.65, help="手写阈值，越高越保守"
    )
    parser.add_argument("--model", type=Path, default=MODEL, help="指定本地 ONNX 模型")
    parser.add_argument("--mask", type=Path, help="输出实际擦除范围 PNG")
    parser.add_argument(
        "--protect", type=Path, help="输入同尺寸灰度蒙版，非黑色区域禁止修改"
    )
    a = parser.parse_args()
    outputs = [a.output] + ([a.mask] if a.mask else [])
    inputs = [a.input, a.model] + ([a.protect] if a.protect else [])
    if not 0 < a.threshold < 1:
        parser.error("阈值应在 0 和 1 之间")
    for i, out in enumerate(outputs):
        if out.suffix.lower() != ".png":
            parser.error("输出文件扩展名必须为 .png")
        for other in inputs + outputs[:i]:
            if out.resolve() == other.resolve() or (
                out.exists() and other.exists() and out.samefile(other)
            ):
                parser.error("输入、输出和蒙版路径不能重复")
    start = time.perf_counter()
    try:
        img = read_image(a.input, "RGB")
        protect = read_image(a.protect, "L") if a.protect else None
        session = None
        if a.mode == "auto":
            try:
                session = load_session(a.model)
            except Exception as err:
                parser.error(f"无法加载 ONNX 模型 {a.model}: {err}")
        result, mask = erase(img, a.mode, a.threshold, protect, session=session)
        for out, arr in zip(outputs, (result, mask)):
            out.parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(arr).save(out)
        print(
            f"已保存 {a.output} | 擦除面积 {np.count_nonzero(mask) / mask.size:.2%} | {time.perf_counter() - start:.2f} 秒"
        )
    except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
