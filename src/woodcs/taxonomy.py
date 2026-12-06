import os, re, csv, json
from collections import defaultdict

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def _genus(label):
    label = re.sub(r"[_\-]+", " ", label).strip()
    return label.split()[0].capitalize() if label else ""


def scan(root):
    labels = defaultdict(int)
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            n = sum(1 for f in os.listdir(p) if f.lower().endswith(IMG_EXT))
            if n:
                labels[d] = n
    return labels


def cross(raw, out_csv, classes_json="results/classes.json"):
    a = scan(os.path.join(raw, "fsdm"))
    b = scan(os.path.join(raw, "tfs"))
    ga = {lab: _genus(lab) for lab in a}
    gb = {lab: _genus(lab) for lab in b}
    shared = sorted(set(ga.values()) & set(gb.values()))
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "original_label", "genus", "images", "keep"])
        for lab, n in a.items():
            w.writerow(["A", lab, ga[lab], n, int(ga[lab] in shared)])
        for lab, n in b.items():
            w.writerow(["B", lab, gb[lab], n, int(gb[lab] in shared)])
    os.makedirs(os.path.dirname(classes_json), exist_ok=True)
    with open(classes_json, "w") as f:
        json.dump({"level": "genus", "classes": shared,
                   "images_A": {g: sum(n for l, n in a.items() if ga[l] == g) for g in shared},
                   "images_B": {g: sum(n for l, n in b.items() if gb[l] == g) for g in shared}}, f, indent=2)
    print("shared genera:", len(shared), shared)
    return shared


def load_map(path):
    m = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["keep"] == "1":
                m[(row["source"], row["original_label"])] = row["genus"]
    return m
