import numpy as np
from PIL import Image


def tissue_fraction(patch):
    g = np.asarray(patch.convert("L"), dtype=np.float32)
    return float(((g > 15) & (g < 245)).mean())


def sliding_patches(img, size=448, stride=224, min_tissue=0.6):
    w, h = img.size
    if w < size or h < size:
        img = img.resize((max(w, size), max(h, size)), Image.BICUBIC)
        w, h = img.size
    xs = list(range(0, w - size + 1, stride)) or [0]
    ys = list(range(0, h - size + 1, stride)) or [0]
    if xs[-1] != w - size: xs.append(w - size)
    if ys[-1] != h - size: ys.append(h - size)
    out = []
    for y in ys:
        for x in xs:
            p = img.crop((x, y, x + size, y + size))
            if tissue_fraction(p) >= min_tissue:
                out.append((x, y, p))
    if not out:
        out.append((xs[0], ys[0], img.crop((xs[0], ys[0], xs[0] + size, ys[0] + size))))
    return out
