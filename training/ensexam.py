"""Local SCUT-EnsExam pairs. No copying, uploading or downloading pages."""
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from erase import ink_map, read_image


@dataclass(frozen=True)
class Pair:
    image: Path
    clean: Path


def index_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            continue
        if path.stem in result:
            raise ValueError(f"Duplicate image stem in {folder}: {path.stem}")
        result[path.stem] = path
    if not result:
        raise ValueError(f"No images in {folder}")
    return result


def split_pairs(root, split, groups=None):
    """Only read official test paths for explicit test requests."""
    if split not in {"train", "val", "test"}:
        raise ValueError(split)
    folder = Path(root) / ("test" if split == "test" else "train")
    images = index_images(folder/"all_images")
    labels = index_images(folder/"all_labels")
    if images.keys() != labels.keys():
        missing = sorted(images.keys() ^ labels.keys())
        raise ValueError(f"Unpaired image/label stems: {missing[:5]}")
    pairs = {k:Pair(images[k], labels[k]) for k in images}
    if split == "test":
        return list(pairs.values())

    mapping = {k:k for k in pairs}
    if groups:
        mapping = {}
        with Path(groups).open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                key, group = row["stem"], row["group"].strip()
                if key in mapping or not group:
                    raise ValueError(f"Duplicate stem or empty group: {key}")
                mapping[key] = group
        if mapping.keys() != pairs.keys():
            raise ValueError("Group CSV must cover exactly the official train split")
    ids = sorted(set(mapping.values()))
    if len(ids) < 2:
        raise ValueError("Need at least two groups for train/validation")
    random.Random(123).shuffle(ids)
    val = set(ids[:max(1,round(0.1*len(ids)))])
    return [p for key,p in pairs.items() if (mapping[key] in val)==(split=="val")]


def read_pair(pair):
    src = read_image(pair.image,"RGB")
    clean = read_image(pair.clean,"RGB")
    if src.shape != clean.shape:
        raise ValueError(f"Unaligned dimensions {pair.image} {src.shape} != {clean.shape}")
    return src,clean


def targets(src, clean):
    """Heuristic masks on aligned RGB pairs, not human labels."""
    changed = cv2.absdiff(src, clean).max(axis=2) > 25
    ink = ink_map(cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY)) > 42
    return changed, ink & ~changed


def page_channels(pair):
    src, clean = read_pair(pair)
    h,w = src.shape[:2]
    scale = min(1,2400/max(h,w))
    if scale < 1:
        dims = (max(1,round(w*scale)),max(1,round(h*scale)))
        src,clean = [cv2.resize(a,dims,interpolation=cv2.INTER_AREA) for a in (src,clean)]
    ink = ink_map(cv2.cvtColor(src,cv2.COLOR_RGB2GRAY))
    hand,printed = targets(src,clean)
    if hand.mean()>0.35:
        raise ValueError(f"Check alignment and label format: {pair.image}")
    stacked = np.stack([ink,hand.astype('uint8')*255,printed.astype('uint8')*255])
    _,h,w = stacked.shape
    if min(h,w)<128:
        stacked=np.pad(stacked,((0,0),(0,max(0,128-h)),(0,max(0,128-w))))
    return stacked


class PatchSampler:
    """Amortize decoding across several batches without keeping the dataset in RAM."""
    def __init__(self,pairs,seed):
        self.pairs=pairs
        self.rng=random.Random(seed)
        self.pages=[]
        self.cursor=0

    def __call__(self,n):
        # Rotate one of four active pages at a time.
        if not self.pages:
            self.pages=[page_channels(p) for p in self.rng.sample(self.pairs,min(4,len(self.pairs)))]
        elif self.cursor%4==0 and len(self.pairs)>len(self.pages):
            k=(self.cursor//4-1)%len(self.pages)
            self.pages[k]=page_channels(self.rng.choice(self.pairs))
        self.cursor+=1
        patches=[]
        for i in range(n):
            a=self.rng.choice(self.pages)
            _,h,w=a.shape
            for _ in range(8 if i%2==0 else 1):
                y,x=self.rng.randint(0,h-128),self.rng.randint(0,w-128)
                patch=a[:,y:y+128,x:x+128]
                if patch[1].any():
                    break
            patches.append(patch)
        return np.stack(patches).astype(np.float32)/255
