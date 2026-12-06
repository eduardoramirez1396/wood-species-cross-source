import os, json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms as T
from .normalize import normalize_resolution
from .patches import sliding_patches


def build_transform(input_size, train, aug):
    ops = [T.Resize((input_size, input_size))]
    if train:
        if aug.get("hflip"): ops.append(T.RandomHorizontalFlip())
        if aug.get("vflip"): ops.append(T.RandomVerticalFlip())
        if aug.get("rot90"): ops.append(T.RandomChoice([T.RandomRotation((k, k)) for k in (0, 90, 180, 270)]))
        cj = aug.get("color_jitter", 0)
        if cj: ops.append(T.ColorJitter(cj, cj, cj, 0))
    ops += [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return T.Compose(ops)


class PatchDataset(Dataset):
    def __init__(self, records, classes, cfg, source_cfg, norm_on, input_size, train):
        self.records = records
        self.cls = {c: i for i, c in enumerate(classes)}
        pre = cfg["preprocessing"]
        self.patch = pre["patch"]
        self.ppm = source_cfg.get("pixels_per_mm")
        self.target = pre["normalization"]["on" if norm_on else "off"]["target_pixels_per_mm"]
        self.tf = build_transform(input_size, train, cfg["training"]["augmentation"])
        self.items = []
        for ri, r in enumerate(records):
            img = Image.open(r["path"]).convert("RGB")
            img = normalize_resolution(img, self.ppm, self.target)
            for x, y, _ in sliding_patches(img, self.patch["size"], self.patch["stride"], self.patch["min_tissue_fraction"]):
                self.items.append((ri, x, y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ri, x, y = self.items[i]
        r = self.records[ri]
        img = Image.open(r["path"]).convert("RGB")
        img = normalize_resolution(img, self.ppm, self.target)
        s = self.patch["size"]
        p = img.crop((x, y, x + s, y + s))
        return self.tf(p), self.cls[r["genus"]], ri


def load_manifest(path, split):
    with open(path) as f:
        m = json.load(f)
    return [r for r in m["images"] if r["split"] == split], m["classes"]
